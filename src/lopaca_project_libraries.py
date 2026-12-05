"""Install named dependencies for a chat project without running its code."""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from functools import partial
from importlib.metadata import distributions
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from xml.etree import ElementTree as ET

from lopaca_platforms import (
    MissingDependencyError,
    SystemDependency,
    project_system_dependency,
    rust_executable,
)
from lopaca_settings import APP_DIR

_PYTHON = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?:==[A-Za-z0-9][A-Za-z0-9_.!+-]*)?")
_NPM = re.compile(r"(?:@[a-z0-9][a-z0-9_.-]*/)?[a-z0-9][a-z0-9_.-]*(?:@[\w.+-]+)?")
_CARGO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*(?:@[\w.+-]+)?")
_GO = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9.-]*\.[a-zA-Z]+(?:/[\w.-]+)+(?:@[\w.+-]+)?")
_COMPOSER = re.compile(r"[a-z0-9][a-z0-9_.-]*/[a-z0-9][a-z0-9_.-]*(?::[\w.+-]+)?")
_VERSION_RANGE = re.compile(r"[0-9vV][0-9vVxXa-zA-Z.*+^~<>=|, -]*|[*^~<>=][0-9a-zA-Z.*+^~<>=|, -]*")
_PACKAGE_ID = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
_VERSION = r"[0-9][A-Za-z0-9.+_-]*"
_NUGET = re.compile(rf"{_PACKAGE_ID}(?:@{_VERSION})?")
_MAVEN = re.compile(rf"{_PACKAGE_ID}:{_PACKAGE_ID}:{_VERSION}")
_SWIFT_REPO = r"[A-Za-z0-9_-]+/[A-Za-z0-9_][A-Za-z0-9_.-]*"
_SWIFT = re.compile(rf"{_SWIFT_REPO}@\d+\.\d+\.\d+(?:-[A-Za-z0-9.-]+)?:{_PACKAGE_ID}")
_PUB = re.compile(rf"[a-z][a-z0-9_]*(?::\^?{_VERSION})?")
_GEM = re.compile(rf"{_PACKAGE_ID}(?:@{_VERSION})?")
_VCPKG = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
_CONAN = re.compile(r"[a-z0-9][a-z0-9_.+-]*(?:/[0-9][a-zA-Z0-9_.+-]*)?")


class MissingProjectToolError(MissingDependencyError):
    pass


_LANGUAGE_NAMES = {
    "javascript": "JavaScript", "typescript": "TypeScript", "php": "PHP",
    "csharp": "C#", "fsharp": "F#", "visual-basic": "Visual Basic .NET",
    "c": "C", "cpp": "C++",
}


def project_dependency_heading(language):
    return f"{_LANGUAGE_NAMES.get(language, language.title())} packages not found"


def _run(args, stage, *, extra_env=None):
    # Run managers in a clean directory, without project startup or package configuration.
    env = {
        key: os.environ[key] for key in (
            "PATH", "LANG", "LC_ALL", "SSL_CERT_FILE", "SSL_CERT_DIR",
            "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
        ) if key in os.environ
    }
    env.update(HOME=str(stage), XDG_CONFIG_HOME=str(stage), XDG_CACHE_HOME=str(stage / "cache"),
               GIT_ALLOW_PROTOCOL="")
    env.update(extra_env or {})
    result = subprocess.run(
        args, cwd=stage, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace", timeout=300, check=False,
    )
    if result.returncode:
        raise ValueError(result.stdout.strip()[-3000:] or f"{Path(args[0]).name} failed.")
    return result.stdout


def _safe_path(path):
    if path.is_symlink():
        raise ValueError(f"Package setup cannot use symbolic link {path.name}.")
    return path


def _publish(stage, project, names, before_manifest):
    """Overlay staged artifacts, allowing package links that stay inside their tree."""
    directories, files, links = [], [], []

    def plan(source, target):
        if source.is_symlink():
            tree = source.relative_to(stage).parts[0]
            link = source.readlink()
            if (tree not in {"node_modules", "vcpkg_installed"} or link.is_absolute()
                    or not source.resolve().is_relative_to(stage / tree) or not source.exists()):
                raise ValueError(f"Unsafe package link {target.relative_to(project)}.")
            if not target.is_symlink() and target.exists():
                raise ValueError(f"Package link would replace {target.relative_to(project)}.")
            links.append((link, target))
            return
        _safe_path(source)
        _safe_path(target)
        if source.is_dir():
            if target.exists() and not target.is_dir():
                raise ValueError(f"Expected a directory at {target.relative_to(project)}.")
            directories.append(target)
            for entry in sorted(source.iterdir()):
                plan(entry, target / entry.name)
        elif source.is_file() and (not target.exists() or target.is_file()):
            files.append((source, target))
        else:
            raise ValueError(f"Cannot install package entry {target.relative_to(project)}.")

    for name in names:
        source = stage / name
        if source.exists() or source.is_symlink():
            plan(source, project / name)
    for name in names:
        source, target = stage / name, project / name
        if source.is_file() and (not target.exists() or target.read_bytes() != source.read_bytes()):
            before_manifest(name)
    for directory in directories:
        _safe_path(directory).mkdir(exist_ok=True)
    for source, target in files:
        with NamedTemporaryFile(dir=target.parent, delete=False) as output:
            temporary = Path(output.name)
        try:
            shutil.copy2(source, temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    for link, target in links:
        target.unlink(missing_ok=True)
        target.symlink_to(link)


def _python_uv():
    bundled = APP_DIR / "tools" / "uv"
    candidates = (str(bundled) if bundled.is_file() and os.access(bundled, os.X_OK) else None,
                  shutil.which("uv"))
    return tuple(dict.fromkeys(path for path in candidates if path))


def _python_environment(project, stage):
    base = str(Path(sys._base_executable).resolve())
    destination = _safe_path(project / ".venv")
    python = destination / "bin" / "python"
    for parent in (destination / "bin", destination / "lib"):
        _safe_path(parent)
    try:
        destination.mkdir()
    except FileExistsError:
        if not _safe_path(destination / "pyvenv.cfg").is_file() or not python.is_file():
            raise ValueError("The project .venv exists but is not usable.") from None
    else:
        failures = []
        for uv in _python_uv():
            try:
                _run([
                    uv, "--no-config", "venv", "--no-python-downloads", "--python", base,
                    "--system-site-packages", str(destination),
                ], stage)
            except (OSError, ValueError) as exc:
                failures.append(str(exc))
                if destination.exists():
                    shutil.rmtree(destination)
                destination.mkdir()
            else:
                break
        else:
            try:
                _run([base, "-I", "-m", "venv", "--system-site-packages", str(destination)], stage)
            except (OSError, ValueError) as exc:
                if destination.exists():
                    shutil.rmtree(destination)
                if "ensurepip is not available" in str(exc) or "No module named venv" in str(exc):
                    raise MissingProjectToolError(
                        "Install your distribution's Python venv package or uv to set up "
                        "Python project dependencies.",
                        system_dependency=project_system_dependency("python"),
                    ) from exc
                detail = failures[0] + "\n" if failures else ""
                raise ValueError(f"Could not create the project .venv. {detail}{exc}") from exc
    return base, destination


def _install_python(project, stage, packages):
    base, destination = _python_environment(project, stage)
    venv_path = str(destination)
    paths = sysconfig.get_paths("venv", vars={"base": venv_path, "platbase": venv_path})
    site = Path(paths["purelib"]).relative_to(project)
    site_path = project
    for component in site.parts:
        site_path = _safe_path(site_path / component)
    if not site_path.is_dir():
        raise ValueError("The project .venv uses a different Python version. Recreate it first.")
    config = destination.joinpath("pyvenv.cfg").read_text()
    probe = (
        "import json; from importlib.metadata import distributions; "
        "print(json.dumps({d.metadata['Name']: d.version for d in distributions() "
        "if d.metadata['Name']}))"
    )
    system = {}
    if re.search(r"^include-system-site-packages\s*=\s*true\s*$", config,
                 re.IGNORECASE | re.MULTILINE):
        system = json.loads(_run([base, "-I", "-c", probe], stage))
    system_versions = {_python_package_name(name): version for name, version in system.items()}
    local_versions = {
        _python_package_name(name): dist.version
        for dist in distributions(path=[str(site_path)]) if (name := dist.metadata["Name"])
    }
    pending, reused_system, reused_project = [], [], []
    for package in packages:
        name, _, version = package.partition("==")
        name = _python_package_name(name)
        local = local_versions.get(name)
        actual = local or system_versions.get(name)
        if actual and (not version or actual == version):
            (reused_project if local else reused_system).append(package)
        else:
            pending.append(package)
    if pending:
        target = stage / site
        target.mkdir(parents=True)
        uv = next(iter(_python_uv()), None)
        index = ["--index-url", "https://pypi.org/simple", "--", *pending]
        if uv:
            command = [
                uv, "--no-config", "pip", "install", "--no-python-downloads",
                "--python", base,
            ]
            env = None
        else:
            # A clean installer venv avoids importing anything from the project venv.
            installer = stage / "installer"
            _run([base, "-I", "-m", "venv", str(installer)], stage)
            command = [str(installer / "bin/python"), "-I", "-m", "pip", "--isolated", "install"]
            env = {"PIP_CONFIG_FILE": os.devnull}
        try:
            _run([*command, "--only-binary=:all:", "--target", str(target), *index], stage,
                 extra_env=env)
        except ValueError as exc:
            if not re.search(r"no matching distribution found|has no wheels|no wheels with|"
                             r"building from source is disabled", str(exc), re.IGNORECASE):
                raise
            _run([*command, "--target", str(target), *index], stage, extra_env=env)
    installed_metadata = _python_metadata(
        [stage / site, site_path], {_python_package_name(p.split("==", 1)[0]) for p in packages},
    )
    result = {
        "installed": pending, "already_installed": reused_project + reused_system,
        "python": "projects/.venv/bin/python",
    }
    if installed_metadata:
        result["python_packages"] = installed_metadata
    return result, (str(site),) if pending else ()


def _python_package_name(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _python_metadata(paths, requested):
    result = {}
    for dist in distributions(path=[str(path) for path in paths]):
        name = dist.metadata["Name"]
        if not name or (key := _python_package_name(name)) not in requested or key in result:
            continue
        imports = (dist.read_text("top_level.txt") or "").splitlines()
        if not imports:
            imports = [
                path.parts[0].split(".", 1)[0] for path in dist.files or ()
                if path.parts and path.suffix in {".py", ".so", ".pyd"}
                and (len(path.parts) == 1 or path.parts[0].isidentifier())
            ]
        result[key] = {
            "version": dist.version,
            "imports": sorted({module for module in imports if module.isidentifier()})[:12],
        }
    return result


def _metadata_json(path):
    # Metadata enriches a successful install; unreadable metadata must not fail the install.
    try:
        return json.loads(path.read_text()) if not path.is_symlink() else {}
    except (OSError, ValueError):
        return {}


def _read_project_file(project, name):
    path = _safe_path(project / name)
    if not path.exists():
        return ""
    if not path.is_file():
        raise ValueError(f"{name} must be a regular project file.")
    return path.read_text()


def _npm_version_installed(project, package, names, locked):
    name = _package_name("npm", package)
    requested = package[len(name) + 1:]
    if name not in names:
        return False
    relative = f"node_modules/{name}"
    info = _metadata_json(project / relative / "package.json")
    entry = locked.get(relative, {})
    if not isinstance(info, dict) or not isinstance(entry, dict):
        return False
    version = info.get("version")
    return bool(
        version and version == entry.get("version") and (not requested or requested == version)
    )


def _install_npm(project, stage, packages, npm):
    manifest = json.loads(_read_project_file(project, "package.json") or "{}")
    if not isinstance(manifest, dict) or "workspaces" in manifest:
        raise ValueError("This package.json needs a workspace-aware npm install command.")
    dependency_keys = ("dependencies", "devDependencies", "optionalDependencies")
    dependencies = {key: manifest.get(key, {}) for key in dependency_keys}
    for entries in dependencies.values():
        if not isinstance(entries, dict) or not all(
            _NPM.fullmatch(name) and isinstance(version, str)
            and (_VERSION_RANGE.fullmatch(version) or version == "latest")
            for name, version in entries.items()
        ):
            raise ValueError("Existing npm dependencies include a custom source or version.")
    names = {name for entries in dependencies.values() for name in entries}
    lock = _metadata_json(project / "package-lock.json")
    locked = lock.get("packages", {}) if isinstance(lock, dict) else {}
    if not isinstance(locked, dict):
        locked = {}
    already = [package for package in packages if _npm_version_installed(
        project, package, names, locked,
    )]
    pending = [package for package in packages if package not in already]
    if not pending:
        return {
            "installed": [], "already_installed": already, "manifest": "projects/package.json",
        }, ()
    (stage / "package.json").write_text(json.dumps({"private": True, **dependencies}))
    _run([
        npm, "install", "--ignore-scripts", "--no-bin-links", "--no-audit", "--no-fund",
        "--registry=https://registry.npmjs.org", "--", *pending,
    ], stage)
    resolved = json.loads((stage / "package.json").read_text())
    manifest["dependencies"] = resolved["dependencies"]
    result = {"installed": pending, "manifest": "projects/package.json"}
    if already:
        result["already_installed"] = already
    lock = json.loads((stage / "package-lock.json").read_text())
    needs_scripts, needs_links = set(), set()
    for path, info in lock.get("packages", {}).items():
        if not path.startswith("node_modules/"):
            continue
        name = path.rsplit("node_modules/", 1)[1]
        if info.get("hasInstallScript") or (stage / path / "binding.gyp").is_file():
            needs_scripts.add(name)
        elif info.get("bin"):
            needs_links.add(name)
    if targets := sorted(needs_scripts | needs_links):
        args = [npm, "rebuild", "--bin-links"]
        if not needs_scripts:
            args.append("--ignore-scripts")
        _run([*args, "--", *targets], stage)
    (stage / "package.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    npm_packages = {}
    for package in packages:
        name = package.rsplit("@", 1)[0] if "@" in package[1:] else package
        info = _metadata_json(stage / "node_modules" / name / "package.json")
        if not isinstance(info, dict) or not info.get("version"):
            continue
        bins = info.get("bin", {})
        exports = info.get("exports")
        npm_packages[name] = {"version": info["version"]}
        if isinstance(bins, str):
            bins = {name.rsplit("/", 1)[-1]: bins}
        if isinstance(bins, dict):
            executables = [f"node_modules/.bin/{item}" for item in bins
                           if re.fullmatch(_PACKAGE_ID, item)
                           and (stage / "node_modules/.bin" / item).is_file()]
            if executables:
                npm_packages[name]["executables"] = executables[:12]
        if isinstance(exports, dict) and any(item.startswith(".") for item in exports):
            npm_packages[name]["exports"] = [name + item[1:] for item, value in exports.items()
                                            if value is not None and item.startswith(".")][:12]
        elif exports:
            npm_packages[name]["exports"] = [name]
    if npm_packages:
        result["npm_packages"] = npm_packages
    return result, (
        "node_modules", "package.json", "package-lock.json",
    )


def _install_rust(project, stage, packages, cargo):
    text = _read_project_file(project, "Cargo.toml") or (
        '[package]\nname = "lopaca-project"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    manifest = tomllib.loads(text)
    if manifest.keys() & {"workspace", "patch", "replace", "target", "lib", "bin"}:
        raise ValueError("This Cargo.toml needs its own approved Cargo command.")
    for key in ("dependencies", "dev-dependencies", "build-dependencies"):
        for options in manifest.get(key, {}).values():
            custom_sources = {"git", "path", "registry", "workspace"}
            if isinstance(options, dict) and options.keys() & custom_sources:
                raise ValueError("Existing Cargo dependencies include a custom source.")
    (stage / "Cargo.toml").write_text(text)
    lock = _read_project_file(project, "Cargo.lock")
    if lock:
        (stage / "Cargo.lock").write_text(lock)
    (stage / "src").mkdir()
    (stage / "src/main.rs").touch()
    env = {"CARGO_HOME": str(stage / ".cargo-home"),
           "RUSTUP_HOME": os.environ.get("RUSTUP_HOME") or str(Path.home() / ".rustup"),
           "RUSTUP_AUTO_INSTALL": "0"}
    if not shutil.which("rustc"):
        env["PATH"] = os.pathsep.join((str(Path(cargo).parent), os.environ.get("PATH", "")))
    _run([cargo, "add", "--", *packages], stage, extra_env=env)
    _run([cargo, "fetch"], stage, extra_env=env)
    return {
        "installed": packages, "manifest": "projects/Cargo.toml",
        "run_with": 'CARGO_HOME="$PWD/.cargo-home" cargo',
    }, ("Cargo.toml", "Cargo.lock", ".cargo-home")


def _install_go(project, stage, packages, go):
    text = _read_project_file(project, "go.mod")
    env = {"GOTOOLCHAIN": "local", "GOWORK": "off", "GOPROXY": "https://proxy.golang.org",
           "GOVCS": "*:off", "GOMODCACHE": str(stage / ".go-modules")}
    if text:
        if re.search(r"^\s*replace\b", text, re.MULTILINE):
            raise ValueError("This go.mod has a custom replacement and needs its own Go command.")
        (stage / "go.mod").write_text(text)
        sums = _read_project_file(project, "go.sum")
        if sums:
            (stage / "go.sum").write_text(sums)
    else:
        _run([go, "mod", "init", "lopaca.local/project"], stage, extra_env=env)
    _run([go, "get", *packages], stage, extra_env=env)
    return {
        "installed": packages, "manifest": "projects/go.mod",
        "run_with": 'GOMODCACHE="$PWD/.go-modules" go',
    }, ("go.mod", "go.sum", ".go-modules")


def _install_php(project, stage, packages, composer):
    manifest = json.loads(_read_project_file(project, "composer.json") or "{}")
    if not isinstance(manifest, dict) or "repositories" in manifest:
        raise ValueError("This composer.json requires a custom repository.")
    requires = {key: manifest.get(key, {}) for key in ("require", "require-dev")}
    (stage / "composer.json").write_text(json.dumps(requires))
    _run([
        composer, "--no-plugins", "--no-scripts", "--no-interaction", "require", "--", *packages,
    ], stage)
    resolved = json.loads((stage / "composer.json").read_text())
    manifest["require"] = resolved["require"]
    (stage / "composer.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    result = {"installed": packages, "manifest": "projects/composer.json"}
    if (stage / "vendor/autoload.php").is_file():
        result["autoload"] = "projects/vendor/autoload.php"
    metadata = _metadata_json(stage / "vendor/composer/installed.json")
    requested = {package.split(":", 1)[0] for package in packages}
    if isinstance(metadata, dict):
        autoload = {}
        for package in metadata.get("packages", ()):
            if package.get("name") in requested:
                prefixes = package.get("autoload", {})
                autoload[package["name"]] = sorted(
                    set(prefixes.get("psr-4", {})) | set(prefixes.get("psr-0", {}))
                )[:12]
        if autoload:
            result["php_namespaces"] = autoload
    return result, (
        "vendor", "composer.json", "composer.lock",
    )


def _project_xml(project, name, root_tag):
    text = _read_project_file(project, name)
    try:
        parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
        root = ET.fromstring(text, parser=parser) if text else ET.Element(root_tag)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid XML in {name}: {exc}") from exc
    namespace, _, tag = root.tag.rpartition("}")
    if tag != root_tag:
        raise ValueError(f"Expected a {root_tag} element in {name}.")
    return root, namespace + "}" if namespace else ""


def _write_xml(path, root):
    namespace, _, _ = root.tag.rpartition("}")
    if namespace:
        ET.register_namespace("", namespace[1:])
    ET.indent(root, space="  ")
    path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")


def _nuget_metadata(stage, requested):
    assets = _metadata_json(stage / "obj/project.assets.json")
    packages = {}
    if not isinstance(assets, dict):
        return packages
    for entries in assets.get("targets", {}).values():
        for reference, info in entries.items():
            name, _, version = reference.partition("/")
            if name.casefold() not in requested or info.get("type") != "package":
                continue
            entry = packages.setdefault(reference, {"version": version, "assemblies": []})
            entry["assemblies"] = sorted(
                set(entry["assemblies"]) | {
                    Path(path).name for path in info.get("compile", {}) if path.endswith(".dll")
                }
            )[:12]
    return packages


def _install_nuget(project, stage, packages, dotnet, *, extension):
    candidates = list(project.glob(f"*{extension}"))
    if len(candidates) != 1:
        raise ValueError(f"NuGet setup expects one {extension} project file at the project root.")
    if not _run([dotnet, "--list-sdks"], stage).strip():
        raise MissingProjectToolError(
            "NuGet project setup needs a .NET SDK.", system_dependency=SystemDependency.DOTNET,
        )
    name = candidates[0].name
    root, ns = _project_xml(project, name, "Project")
    sdk = root.get("Sdk")
    if sdk not in {"Microsoft.NET.Sdk", "Microsoft.NET.Sdk.Web"}:
        raise ValueError("Use an approved restore command for this .NET SDK configuration.")
    if (project / "Directory.Packages.props").exists() or root.find(
        f"{ns}PropertyGroup/{ns}ManagePackageVersionsCentrally"
    ) is not None:
        raise ValueError("Use an approved restore command for centrally managed .NET packages.")

    # Restore against literal framework names and plain package references in isolation.
    staged = ET.Element("Project", Sdk=sdk)
    properties = ET.SubElement(staged, "PropertyGroup")
    framework_tags = ("TargetFramework", "TargetFrameworks")
    frameworks = [
        (tag, node.text or "") for tag in framework_tags
        for node in root.findall(f"{ns}PropertyGroup/{ns}{tag}")
    ]
    if len(frameworks) != 1 or not re.fullmatch(r"[\w.-]+(?:;[\w.-]+)*", frameworks[0][1]):
        raise ValueError("NuGet setup needs a literal TargetFramework or TargetFrameworks value.")
    ET.SubElement(properties, frameworks[0][0]).text = frameworks[0][1]
    staged_refs = ET.SubElement(staged, "ItemGroup")
    references = {}
    updates = None
    for group in root.findall(f"{ns}ItemGroup"):
        for ref in group.findall(f"{ns}PackageReference"):
            if key := ref.get("Include", "").casefold():
                references.setdefault(key, []).append((group, ref))

    requested_ids = set()
    for package in packages:
        package_id, _, requested = package.partition("@")
        key = package_id.casefold()
        if key in requested_ids:
            raise ValueError(f"Use one package specification for {package_id}.")
        requested_ids.add(key)
        matches = references.get(key, ())
        if matches:
            group, ref = matches[0]
            if len(matches) != 1 or group.get("Condition") or ref.get("Condition"):
                raise ValueError(f"Conditional package {package_id} needs an approved command.")
        else:
            if updates is None:
                updates = ET.SubElement(root, f"{ns}ItemGroup")
            ref = ET.SubElement(updates, f"{ns}PackageReference", Include=package_id)
        child_version = ref.find(f"{ns}Version")
        version = requested or ref.get("Version") or (
            child_version.text if child_version is not None else None
        ) or "*"
        if not re.fullmatch(r"[0-9A-Za-z.*+_\-[\](), ]+", version):
            raise ValueError(f"Use an approved command to resolve the version of {package_id}.")
        if child_version is None:
            ref.set("Version", version)
        else:
            child_version.text = version
        ET.SubElement(staged_refs, "PackageReference", Include=package_id,
                      Version=f"[{requested}]" if requested else version)

    (stage / "NuGet.Config").write_text(
        '<configuration><packageSources><clear/><add key="nuget.org" '
        'value="https://api.nuget.org/v3/index.json"/></packageSources></configuration>\n'
    )
    _write_xml(stage / name, staged)
    _run([
        dotnet, "restore", name, "--configfile", "NuGet.Config",
        "--packages", str(stage / ".nuget-packages"),
        "-p:ImportDirectoryBuildProps=false", "-p:ImportDirectoryBuildTargets=false",
        "-p:ImportDirectoryPackagesProps=false",
    ], stage, extra_env={
        "DOTNET_CLI_TELEMETRY_OPTOUT": "1", "DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE": "true",
    })
    _write_xml(stage / name, root)
    result = {
        "installed": packages, "manifest": f"projects/{name}",
        "run_with": 'NUGET_PACKAGES="$PWD/.nuget-packages" dotnet',
    }
    if metadata := _nuget_metadata(stage, requested_ids):
        result["nuget_packages"] = metadata
    return result, (name, ".nuget-packages")


def _install_maven(project, stage, packages, maven):
    name = "pom.xml"
    has_pom = (project / name).exists()
    if not has_pom and any(project.glob("build.gradle*")):
        raise ValueError("Use an approved Gradle command for this project's dependencies.")
    root, ns = _project_xml(project, name, "project")
    staged, _ = _project_xml(stage, name, "project")
    layout = (("modelVersion", "4.0.0"), ("groupId", "lopaca.local"),
              ("artifactId", "project"), ("version", "1.0.0"))
    for tag, value in layout:
        ET.SubElement(staged, tag).text = value
        if not has_pom:
            ET.SubElement(root, tag).text = value
    dependencies = root.find(f"{ns}dependencies")
    if dependencies is None:
        dependencies = ET.SubElement(root, f"{ns}dependencies")
    staged_dependencies = ET.SubElement(staged, "dependencies")
    requested_ids = set()
    for package in packages:
        group, artifact, version = package.split(":")
        if (group, artifact) in requested_ids:
            raise ValueError(f"Use one version for {group}:{artifact}.")
        requested_ids.add((group, artifact))
        ref = next((
            entry for entry in dependencies.findall(f"{ns}dependency")
            if entry.findtext(f"{ns}groupId") == group
            and entry.findtext(f"{ns}artifactId") == artifact
            and entry.findtext(f"{ns}type", "jar") == "jar"
            and entry.find(f"{ns}classifier") is None
        ), None)
        if ref is None:
            ref = ET.SubElement(dependencies, f"{ns}dependency")
            ET.SubElement(ref, f"{ns}groupId").text = group
            ET.SubElement(ref, f"{ns}artifactId").text = artifact
        node = ref.find(f"{ns}version")
        if node is None:
            node = ET.SubElement(ref, f"{ns}version")
        node.text = version
        staged_ref = ET.SubElement(staged_dependencies, "dependency")
        for tag, value in (("groupId", group), ("artifactId", artifact), ("version", version)):
            ET.SubElement(staged_ref, tag).text = value

    (stage / "global-settings.xml").write_text("<settings/>\n")
    (stage / "settings.xml").write_text(
        "<settings><mirrors><mirror><id>central</id><mirrorOf>*</mirrorOf>"
        "<url>https://repo.maven.apache.org/maven2</url></mirror></mirrors></settings>\n"
    )
    _write_xml(stage / name, staged)
    _run([
        maven, "--batch-mode", "--no-transfer-progress", "-gs", "global-settings.xml",
        "-s", "settings.xml", f"-Dmaven.repo.local={stage / '.maven-repository'}",
        "org.apache.maven.plugins:maven-dependency-plugin:3.9.0:resolve",
    ], stage, extra_env=_java_environment())
    _write_xml(stage / name, root)
    return {
        "installed": packages, "manifest": f"projects/{name}",
        "run_with": 'mvn -Dmaven.repo.local="$PWD/.maven-repository"',
    }, (name, ".maven-repository")


_GRADLE_BUILDS = ("build.gradle.kts", "build.gradle")


def _java_home():
    java_home = os.environ.get("JAVA_HOME")
    if java_home and os.access(Path(java_home) / "bin" / "javac", os.X_OK):
        return java_home
    return None


def _java_environment():
    java_home = _java_home()
    return {"JAVA_HOME": java_home} if java_home else None


def _java_development_available():
    return bool(_java_home() or shutil.which("javac"))


def _install_gradle(project, stage, packages, gradle):
    if not _java_development_available():
        raise MissingProjectToolError(
            "Gradle needs a Java JDK.", system_dependency=SystemDependency.JAVA,
        )
    builds = [name for name in _GRADLE_BUILDS if (project / name).exists()]
    settings = ("settings.gradle", "settings.gradle.kts")
    if len(builds) > 1 or (not builds and any((project / name).exists() for name in settings)):
        raise ValueError(
            "Gradle setup needs one root build file with an implementation configuration."
        )
    if any(
        re.search(
            r'''(?m)^\s*include(?:Build)?\s*(?:\(|["'])''', _read_project_file(project, name),
        )
        for name in settings
    ):
        raise ValueError("Use an approved Gradle command for a multi-project build.")
    name = builds[0] if builds else "build.gradle"
    source = _read_project_file(project, name) if builds else (
        "plugins { id 'java' }\nrepositories { mavenCentral() }\n"
    )
    if "org.jetbrains.kotlin.multiplatform" in source or re.search(
        r'''\bkotlin\(["']multiplatform["']\)''', source,
    ):
        raise ValueError("Use an approved setup for Kotlin Multiplatform source-set dependencies.")
    declarations = []
    requested = set()
    for package in packages:
        group_artifact, _, version = package.rpartition(":")
        if group_artifact in requested:
            raise ValueError(f"Use one Gradle version for {group_artifact}.")
        requested.add(group_artifact)
        existing = re.findall(
            rf'\b(?:implementation\s*\(?|add\(\s*["\']implementation["\']\s*,)'
            rf'\s*["\']{re.escape(group_artifact)}:([^"\']+)["\']', source,
        )
        if existing and existing != [version]:
            raise ValueError(f"Update the existing Gradle declaration for {group_artifact} first.")
        if not existing:
            declarations.append(f'    add("implementation", "{package}")')

    (stage / "settings.gradle").write_text('rootProject.name = "lopaca-dependencies"\n')
    (stage / "build.gradle").write_text(
        'plugins { id "java" }\nrepositories { mavenCentral() }\n'
        'dependencies {\n'
        + "".join(f'    implementation("{package}")\n' for package in packages)
        + '}\ntasks.register("lopacaResolve") {\n'
        '    doLast { configurations.runtimeClasspath.files }\n}\n'
    )
    cache = ".lopaca-gradle"
    _run([gradle, "--no-daemon", "--gradle-user-home", str(stage / cache), "lopacaResolve"], stage,
         extra_env=_java_environment())
    if declarations:
        source = source.rstrip() + "\n\ndependencies {\n" + "\n".join(declarations) + "\n}\n"
    (stage / name).write_text(source)
    return {
        "installed": packages, "manifest": f"projects/{name}",
        "run_with": f'gradle --gradle-user-home "$PWD/{cache}"',
    }, (name, cache)


def _swift_manifest(packages):
    requirements, products = {}, []
    for package in packages:
        spec, product = package.split(":")
        repo, version = spec.split("@")
        identity = repo.rsplit("/", 1)[-1].removesuffix(".git").lower()
        previous = requirements.setdefault(identity, (repo, version))
        if previous != (repo, version):
            raise ValueError(f"Use one Swift repository and version for {identity}.")
        products.append(f'            .product(name: "{product}", package: "{identity}"),')
    dependencies = [
        f'        .package(url: "https://github.com/{repo}", exact: "{version}"),'
        for repo, version in requirements.values()
    ]
    return (
        "// swift-tools-version: 5.9\n"
        f"// Lopaca dependencies: {json.dumps(packages)}\n"
        'import PackageDescription\n\nlet package = Package(\n    name: "App",\n'
        '    dependencies: [\n' + "\n".join(dependencies) + '\n    ],\n'
        '    targets: [.executableTarget(name: "App", dependencies: [\n'
        + "\n".join(products) + '\n    ])]\n)\n'
    )


def _install_swift(project, stage, packages, swift):
    name = "Package.swift"
    previous = []
    if (project / name).exists():
        source = _read_project_file(project, name)
        marker = re.search(r"^// Lopaca dependencies: (\[.*\])$", source, re.MULTILINE)
        if marker:
            try:
                previous = json.loads(marker[1])
            except ValueError:
                previous = None
        if not (
            isinstance(previous, list)
            and all(isinstance(item, str) and _SWIFT.fullmatch(item) for item in previous)
            and source == _swift_manifest(previous)
        ):
            raise ValueError("This custom Package.swift needs an approved SwiftPM command.")
    replaced = {_package_name("swift", item) for item in packages}
    all_packages = [item for item in previous if _package_name("swift", item) not in replaced]
    all_packages.extend(packages)
    (stage / name).write_text(_swift_manifest(all_packages))
    (stage / "Sources" / "App").mkdir(parents=True)
    (stage / "Sources" / "App" / "main.swift").touch()
    cache = ".lopaca-swift"
    _run(
        [swift, "package", "--scratch-path", str(stage / cache), "--disable-dependency-cache",
         "resolve"],
        stage, extra_env={"GIT_ALLOW_PROTOCOL": "https", "GIT_TERMINAL_PROMPT": "0"},
    )
    return {
        "installed": packages, "manifest": f"projects/{name}",
        "entry_point": "Sources/App/main.swift",
        "run_with": f'swift run --scratch-path "$PWD/{cache}" App',
    }, (name, "Package.resolved", cache)


def _install_pub(project, stage, packages, executable):
    name = "pubspec.yaml"
    manifest = _read_project_file(project, name)
    if not manifest.strip():
        raise ValueError("Create pubspec.yaml before adding Dart or Flutter dependencies.")
    (stage / name).write_text(manifest)
    lock = _read_project_file(project, "pubspec.lock")
    if lock:
        (stage / "pubspec.lock").write_text(lock)
    env = {"PUB_CACHE": str(stage / ".pub-cache"), "FLUTTER_SUPPRESS_ANALYTICS": "true"}
    _run([executable, "pub", "add", "--no-precompile", "--no-example", *packages], stage,
         extra_env=env)
    return {
        "installed": packages, "manifest": f"projects/{name}",
        "run_with": f'PUB_CACHE="$PWD/.pub-cache" {Path(executable).name}',
    }, (name, "pubspec.lock", ".pub-cache")


_GEM_SOURCE = re.compile(r'''source\s+(['"])https://rubygems\.org/?\1''')
_GEM_LINE = re.compile(rf'''gem\s+(['"])({_PACKAGE_ID})\1(?:,\s*(['"])([^'"\n]+)\3)?''')


def _install_ruby(project, stage, packages, bundle):
    lines = _read_project_file(project, "Gemfile").splitlines()
    locations = {}
    for index, line in enumerate(lines):
        code = line.strip()
        if not code or code.startswith("#") or _GEM_SOURCE.fullmatch(code):
            continue
        match = _GEM_LINE.fullmatch(code)
        if not match or (match[4] and not _VERSION_RANGE.fullmatch(match[4])):
            raise ValueError("This Gemfile needs an approved Bundler command.")
        locations[match[2]] = index
    if not any(_GEM_SOURCE.fullmatch(line.strip()) for line in lines):
        lines.insert(0, 'source "https://rubygems.org"')
        locations = {name: index + 1 for name, index in locations.items()}
    for package in packages:
        gem, _, version = package.partition("@")
        code = f'gem "{gem}"' + (f', "{version}"' if version else "")
        if gem not in locations:
            locations[gem] = len(lines)
            lines.append(code)
        elif version:
            lines[locations[gem]] = code
    (stage / "Gemfile").write_text("\n".join(lines) + "\n")
    lock = _read_project_file(project, "Gemfile.lock")
    if lock:
        sections = {line for line in lock.splitlines() if line and not line[0].isspace()}
        sources = re.findall(r"^  remote: (.+)$", lock, re.MULTILINE)
        if (sections - {"GEM", "PLATFORMS", "DEPENDENCIES", "CHECKSUMS", "BUNDLED WITH"}
                or sources not in (["https://rubygems.org"], ["https://rubygems.org/"])):
            raise ValueError("This Gemfile.lock needs an approved Bundler command.")
        (stage / "Gemfile.lock").write_text(lock)
    env = {
        "BUNDLE_PATH": "vendor/bundle", "BUNDLE_DISABLE_SHARED_GEMS": "true",
        "BUNDLE_PLUGINS": "false", "BUNDLE_VERSION": "system",
    }
    _run([bundle, "cache", "--no-install"], stage, extra_env=env)
    _run([bundle, "install", "--local"], stage, extra_env=env)
    return {
        "installed": packages, "manifest": "projects/Gemfile",
        "run_with": "BUNDLE_PATH=vendor/bundle bundle exec ruby",
    }, ("Gemfile", "Gemfile.lock", "vendor")


_CMAKE_CONFIG = re.compile(r"([\w.+-]+?)(?:Config|-config)\.cmake")
_CMAKE_IMPORTED = re.compile(
    r'^[ \t]*add_library\s*\(\s*"?([\w.:+-]+)"?\s+(?:[A-Z_]+\s+)*IMPORTED\b',
    re.MULTILINE | re.IGNORECASE,
)


def _cmake_metadata(folders, root):
    """Read package names and literal imported targets without evaluating CMake files."""
    packages = []
    for folder in folders:
        files = sorted(path for path in folder.glob("*.cmake") if not path.is_symlink())
        for config in files:
            match = _CMAKE_CONFIG.fullmatch(config.name)
            if not match or not config.is_file():
                continue
            name = match[1]
            targets = set()
            target_prefixes = (name.casefold() + "targets", name.casefold() + "-targets")
            for path in files:
                if path != config and not path.name.casefold().startswith(target_prefixes):
                    continue
                try:
                    with path.open(encoding="utf-8", errors="replace") as file:
                        targets.update(_CMAKE_IMPORTED.findall(file.read(131_072)))
                except OSError:
                    continue
            packages.append({
                "name": name, "config": f"projects/{config.relative_to(root)}",
                "targets": sorted(targets)[:12],
            })
            if len(packages) == 24:
                return packages
    return packages


def _install_conan(project, stage, packages):
    optional_conan = APP_DIR / ".venv/bin/conan"
    conan = str(optional_conan) if os.access(optional_conan, os.X_OK) else shutil.which("conan")
    compiler = shlex.split(os.environ.get("CXX", ""))
    has_compiler = any(shutil.which(name) for name in (*compiler[:1], "c++", "g++", "clang++"))
    tools_missing = not has_compiler or not shutil.which("cmake")
    if not conan:
        raise MissingProjectToolError(
            "Conan 2 is required to add C and C++ libraries. It uses a C/C++ compiler and CMake "
            "when building packages.",
            system_dependency=project_system_dependency("cpp") if tools_missing else None,
            python_package="conan",
        )
    if tools_missing:
        raise MissingProjectToolError(
            "Conan needs a C/C++ compiler and CMake to configure and build these libraries.",
            system_dependency=project_system_dependency("cpp"),
        )
    requirements = {}
    for package in packages:
        name, _, version = package.partition("/")
        if name in requirements:
            raise ValueError(f"Use one Conan version for {name}.")
        requirements[name] = version

    name = "conanfile.txt"
    if (project / "conanfile.py").exists() and not (project / name).is_file():
        raise ValueError("Run project-authored conanfile.py through a reviewed command, or use "
                         "a conanfile.txt for automatic dependency installation.")
    lines = _read_project_file(project, name).splitlines()
    start = next((index + 1 for index, line in enumerate(lines) if line.strip() == "[requires]"),
                 None)
    if start is None:
        lines.extend(("", "[requires]") if lines else ("[requires]",))
        start = len(lines)
    end = next((
        index for index, line in enumerate(lines[start:], start) if line.strip().startswith("[")
    ), len(lines))
    for index in range(start, end):
        package, _, version = lines[index].strip().partition("/")
        if version and (requested := requirements.pop(package, "")):
            lines[index] = f"{package}/{requested}"
    lines[end:end] = [f"{name}/{version or '[>=0]'}" for name, version in requirements.items()]
    sections = {line.strip() for line in lines if line.strip().startswith("[")}
    generators = [] if "[generators]" in sections else ["-g", "CMakeDeps", "-g", "CMakeToolchain"]
    (stage / name).write_text("\n".join(lines) + "\n")
    # Conan's generated files embed absolute package paths, so keep its fresh cache in projects.
    install_dir = Path(mkdtemp(prefix=".conan-install-", dir=project))
    build_files = install_dir / "generators"
    env = {"CONAN_HOME": str(install_dir / "cache"), "GIT_ALLOW_PROTOCOL": "https"}
    env.update({key: os.environ[key] for key in ("CC", "CXX") if key in os.environ})
    try:
        _run([conan, "profile", "detect"], stage, extra_env=env)
        _run([
            conan, "install", name, "--build=missing", "-of", str(build_files),
            "-s", "build_type=Release", *generators,
        ], stage, extra_env=env)
    except BaseException:
        shutil.rmtree(install_dir, ignore_errors=True)
        raise
    relative_build = build_files.relative_to(project)
    result = {
        "installed": packages, "manifest": f"projects/{name}",
        "build_files": f"projects/{relative_build}",
    }
    if metadata := _cmake_metadata([build_files], project):
        result["cmake_packages"] = metadata
    if generators and "[layout]" not in sections:
        result["configure_command"] = (
            "cmake --fresh -S . -B build "
            f'-DCMAKE_TOOLCHAIN_FILE="$PWD/{relative_build}/conan_toolchain.cmake" '
            "-DCMAKE_BUILD_TYPE=Release"
        )
    return result, (name,)


def _install_vcpkg(project, stage, packages, vcpkg):
    name = "vcpkg.json"
    manifest = json.loads(_read_project_file(project, name) or "{}")
    if (not isinstance(manifest, dict) or "configuration" in manifest
            or (project / "vcpkg-configuration.json").exists()):
        raise ValueError("This vcpkg manifest needs its own approved install command.")
    dependencies = manifest.setdefault("dependencies", [])
    if not isinstance(dependencies, list):
        raise ValueError("Expected a dependencies list in vcpkg.json.")
    names = [item.get("name") if isinstance(item, dict) else item for item in dependencies]
    if not all(isinstance(port, str) and _VCPKG.fullmatch(port) for port in names):
        raise ValueError("Expected named dependencies in vcpkg.json.")
    dependencies.extend(package for package in packages if package not in names)
    (stage / name).write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    cache = os.environ.get("VCPKG_DEFAULT_BINARY_CACHE") or str(
        Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "vcpkg/archives"
    )
    downloads = stage / "downloads"
    downloads.mkdir()
    env = {"VCPKG_DISABLE_METRICS": "1", "VCPKG_DOWNLOADS": str(downloads)}
    args = [
        vcpkg, "install", "--only-binarycaching", "--binarysource=clear",
        f"--x-buildtrees-root={stage / 'buildtrees'}", f"--x-packages-root={stage / 'packages'}",
    ]
    if Path(cache).is_dir():
        env["VCPKG_DEFAULT_BINARY_CACHE"] = cache
        args.append("--binarysource=default,read")
    try:
        _run(args, stage, extra_env=env)
    except ValueError as exc:
        if "CACHE_MISSING" not in str(exc):
            raise
        args.remove("--only-binarycaching")
        env["GIT_ALLOW_PROTOCOL"] = "https"
        _run(args, stage, extra_env=env)
    result = {"installed": packages, "manifest": f"projects/{name}"}
    folders = (port_dir for port in packages
               for port_dir in sorted((stage / "vcpkg_installed").glob(f"*/share/{port}")))
    if metadata := _cmake_metadata(folders, stage):
        result["cmake_packages"] = metadata
    return result, (name, "vcpkg_installed")


def _install_native(project, stage, packages):
    if (project / "vcpkg.json").is_file() and (vcpkg := shutil.which("vcpkg")):
        if not all(_VCPKG.fullmatch(package) for package in packages):
            raise ValueError("This project uses vcpkg. Use port names like fmt or zlib.")
        return _install_vcpkg(project, stage, packages, vcpkg)
    return _install_conan(project, stage, packages)


_LANGUAGES = {
    "python": (_PYTHON, "pip", None),
    "javascript": (_NPM, "npm", _install_npm),
    "typescript": (_NPM, "npm", _install_npm),
    "rust": (_CARGO, "cargo", _install_rust),
    "go": (_GO, "go", _install_go),
    "php": (_COMPOSER, "composer", _install_php),
    "csharp": (_NUGET, "dotnet", partial(_install_nuget, extension=".csproj")),
    "fsharp": (_NUGET, "dotnet", partial(_install_nuget, extension=".fsproj")),
    "visual-basic": (_NUGET, "dotnet", partial(_install_nuget, extension=".vbproj")),
    "java": (_MAVEN, "mvn", _install_maven),
    "kotlin": (_MAVEN, "mvn", _install_maven),
    "gradle": (_MAVEN, "gradle", _install_gradle),
    "swift": (_SWIFT, "swift", _install_swift),
    "dart": (_PUB, "dart", _install_pub),
    "flutter": (_PUB, "flutter", _install_pub),
    "ruby": (_GEM, "bundle", _install_ruby),
    "c": (_CONAN, "conan", None),
    "cpp": (_CONAN, "conan", None),
}
PROJECT_LIBRARY_LANGUAGES = tuple(_LANGUAGES)

_PROJECT_RUNTIME_TOOLS = {
    "npm": ("node",),
    "composer": ("php",),
    "bundle": ("ruby",),
}


def _rust_project_executable():
    cargo, rustc, rustup = (rust_executable(name) for name in ("cargo", "rustc", "rustup"))
    if rustup:
        try:
            proxies = any(path and Path(rustup).samefile(path) for path in (cargo, rustc))
        except OSError:
            proxies = True
        if proxies or not (cargo and rustc):
            check = subprocess.run(
                [rustup, "which", "cargo"], cwd="/", stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=10,
            )
            if check.returncode:
                raise MissingProjectToolError(
                    "Rustup needs a configured Rust toolchain with Cargo and rustc.",
                    system_dependency=SystemDependency.RUSTUP_EXISTING,
                )
            if cargo := check.stdout.strip():
                return cargo
    if cargo and rustc:
        return cargo
    raise MissingProjectToolError(
        "Project dependency setup needs Cargo and rustc.",
        system_dependency=(
            SystemDependency.RUST_DISTRO_TOOLS if cargo or rustc
            else project_system_dependency("rust")
        ),
    )


def _project_executable(manager, language):
    if manager == "cargo":
        return _rust_project_executable()
    dependency = project_system_dependency("gradle" if manager == "gradle" else language)
    tools = _PROJECT_RUNTIME_TOOLS.get(manager, ())
    executable = shutil.which(manager)
    missing = [tool for tool in tools if not shutil.which(tool)]
    if manager == "mvn" and not _java_development_available():
        missing.append("a Java JDK")
    if not executable:
        missing.insert(0, manager)
    if missing:
        detail = {
            "gradle": "Install a current Gradle release. Gradle 4.4 is too old.",
            "swift": (
                "Swift Package Manager comes with the Swift SDK."
                if dependency
                else "Install the Swift SDK from swift.org to use Swift Package Manager."
            ),
            "dart": "Install the Dart SDK to use Pub.",
            "flutter": "Install the Flutter SDK to use Flutter's Pub tooling.",
        }.get(manager, "Project dependency setup needs these tools on PATH.")
        raise MissingProjectToolError(
            f"Missing {', '.join(missing)}. {detail}", system_dependency=dependency,
        )
    return executable


_INSTALL_RECORD = ".lopaca-library-installs.json"


def _artifact_stamp(project, names):
    digest = hashlib.sha256()
    for name in names:
        relative = Path(name)
        if not relative.parts or relative.is_absolute() or ".." in relative.parts:
            return None
        path = project / relative
        if not path.exists() or not path.resolve().is_relative_to(project):
            return None
        try:
            paths = sorted(path.rglob("*")) if path.is_dir() else [path]
            for entry in paths:
                info = entry.lstat()
                digest.update(os.fsencode(entry.relative_to(project)))
                digest.update(f"\0{info.st_size}:{info.st_mtime_ns}:{info.st_mode}\n".encode())
        except OSError:
            return None
    return digest.hexdigest()


def _record_install(project, records, key, result, packages, artifacts):
    names = {name for name in artifacts if (project / name).exists()}
    if build_files := result.get("build_files"):
        # Conan needs both the generated build files and the package cache beside them.
        names.add(Path(build_files.removeprefix("projects/")).parent.as_posix())
    if not any((project / name).is_dir() for name in names):
        return
    names = sorted(names)
    if not (stamp := _artifact_stamp(project, names)):
        return
    records[key] = {"packages": packages, "result": result, "artifacts": names, "stamp": stamp}
    destination = project / _INSTALL_RECORD
    temporary = None
    try:
        with NamedTemporaryFile(dir=project, mode="w", encoding="utf-8", delete=False) as output:
            temporary = Path(output.name)
            json.dump(records, output)
        temporary.replace(destination)
    except OSError:
        return
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _package_name(manager, package):
    if manager == "npm" and package.startswith("@"):
        return "@" + package[1:].split("@", 1)[0]
    if manager in {"mvn", "gradle"}:
        return package.rsplit(":", 1)[0]
    if manager == "swift":
        repo, suffix = package.split("@")
        return f"{repo.casefold()}:{suffix.split(':', 1)[1]}"
    name = package.split({"conan": "/", "composer": ":", "dart": ":", "flutter": ":"}
                         .get(manager, "@"), 1)[0]
    return name.casefold() if manager == "dotnet" else name


def _installed_request(manager, package, known):
    if package in known:
        return True
    name = _package_name(manager, package)
    unpinned = package.casefold() == name if manager == "dotnet" else package == name
    return unpinned and any(_package_name(manager, item) == name for item in known)


def _verified_install(project, entry):
    if (not isinstance(entry, dict) or not isinstance(entry.get("result"), dict)
            or not isinstance(entry.get("packages"), list)
            or not isinstance(entry.get("artifacts"), list) or not entry.get("stamp")):
        return {}
    if not all(isinstance(item, str) for field in ("packages", "artifacts")
               for item in entry[field]):
        return {}
    return entry if _artifact_stamp(project, entry["artifacts"]) == entry["stamp"] else {}


def _system_native_libraries(project, stage, packages):
    if any((project / name).exists() for name in ("conanfile.txt", "conanfile.py", "vcpkg.json")):
        return None
    executable = shutil.which("pkg-config")
    if executable is None:
        return None
    modules = {}
    for package in packages:
        name, _, version = package.partition("/")
        for module in (name, f"lib{name}"):
            try:
                found = _run([executable, "--modversion", "--", module], stage).strip()
            except (OSError, ValueError, subprocess.TimeoutExpired):
                continue
            if re.fullmatch(_VERSION, found) and (not version or version == found):
                modules[package] = module
                break
        if package not in modules:
            return None
    return {"installed": [], "already_installed": packages, "pkg_config_packages": modules}


def install_project_libraries(project, language, packages, *, before_manifest):
    if language not in _LANGUAGES:
        raise ValueError(f"No package manager supported for {language}.")
    pattern, manager, install = _LANGUAGES[language]
    if language in {"java", "kotlin"} and any(
        (project / name).exists() for name in _GRADLE_BUILDS
    ):
        manager, install = "gradle", _install_gradle
    if not all(pattern.fullmatch(package) for package in packages):
        detail = {
            "mvn": "Use Maven coordinates like group:artifact:version.",
            "gradle": "Use Gradle coordinates like group:artifact:version.",
            "swift": "Use Swift packages like apple/swift-argument-parser@1.6.1:ArgumentParser.",
            "conan": "Use Conan names like fmt or fmt/11.2.0, or port names for vcpkg projects.",
            "dart": "Use Pub package names like http or http:1.2.0.",
            "flutter": "Use Pub package names like http or http:1.2.0.",
            "dotnet": "Use NuGet names like Newtonsoft.Json or Newtonsoft.Json@13.0.3.",
            "bundle": "Use gem names like rake or rake@13.2.1.",
        }.get(manager, f"Use named {manager} packages, with an optional exact version.")
        raise ValueError(detail)
    records = _metadata_json(project / _INSTALL_RECORD) if language != "python" else {}
    if not isinstance(records, dict):
        records = {}
    native_vcpkg = (
        manager == "conan" and (project / "vcpkg.json").is_file() and shutil.which("vcpkg")
    )
    key = "vcpkg" if native_vcpkg else manager
    entry = _verified_install(project, records.get(key))
    previous = entry.get("packages", ())
    already = [package for package in packages if _installed_request(manager, package, previous)]
    if already == packages:
        return {**entry["result"], "installed": [], "already_installed": already}

    pending = [package for package in packages if package not in already]
    with TemporaryDirectory(prefix="lopaca-libraries-") as directory:
        stage = Path(directory)
        if language == "python":
            result, artifacts = _install_python(project, stage, pending)
        elif manager == "conan":
            if not already and (system := _system_native_libraries(project, stage, pending)):
                return system
            result, artifacts = _install_native(project, stage, pending)
        else:
            executable = _project_executable(manager, language)
            result, artifacts = install(project, stage, pending, executable)
        _publish(stage, project, artifacts, before_manifest)
        if language != "python" and result.get("installed"):
            for field, data in entry.get("result", {}).items():
                if isinstance(data, dict):
                    result[field] = {**data, **result.get(field, {})}
            if already:
                result["already_installed"] = already + result.get("already_installed", [])
            replaced = {_package_name(manager, package) for package in pending}
            known = [package for package in previous
                     if _package_name(manager, package) not in replaced]
            known.extend(pending)
            _record_install(project, records, key, result, known, artifacts)
        return result
