#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

title='Lopaca could not start'
install_check=false
if [[ "${1:-}" == --check-install ]]; then
    title='Install Lopaca'
    install_check=true
fi

dialog=''
if [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    if command -v zenity >/dev/null; then
        dialog=zenity
    elif command -v kdialog >/dev/null; then
        dialog=kdialog
    fi
fi

show_problem() {
    local message="$1" heading="${2:-$title}"
    printf '%s\n' "$message" >&2
    if [[ "$dialog" == zenity ]]; then
        zenity --error --no-markup --title="$heading" --text="$message" || true
    elif [[ "$dialog" == kdialog ]]; then
        kdialog --title "$heading" --error "$message" || true
    elif [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]] && command -v notify-send >/dev/null; then
        notify-send "$heading" "$message" || true
    fi
}

offer_desktop_install() {
    local message="$1" answer
    if [[ "$dialog" == zenity ]]; then
        zenity --question --no-markup --title="$title" --text="$message" \
            --ok-label='Install dependencies' --cancel-label='Skip'
    elif [[ "$dialog" == kdialog ]]; then
        kdialog --title "$title" --yes-label 'Install dependencies' --no-label 'Skip' \
            --yesno "$message"
    elif [[ -t 0 ]]; then
        printf '%s\n\n' "$message" >&2
        read -r -p 'Install dependencies? [y/N]: ' answer &&
            [[ "$answer" == [Yy] || "$answer" == [Yy][Ee][Ss] ]]
    else
        show_problem "$message"$'\n\nRun Lopaca from a terminal to install the dependencies.'
        return 1
    fi
}

if ! command -v python3 >/dev/null; then
    message="The python3 command was not found. Lopaca needs Python 3.13 or newer."
    if "$install_check"; then
        show_problem "$message"$'\n\nLopaca will still install. Install Python before opening it.'
        exit 0
    fi
    show_problem "$message"
    exit 1
fi

# An older interpreter must be able to parse this check before loading Lopaca modules.
if ! error=$(python3 -I -c '
import sys
if sys.version_info < (3, 13):
    sys.exit("Lopaca requires Python 3.13 or newer. Found Python " + sys.version.split()[0] + ".")
' 2>&1); then
    if "$install_check"; then
        title='Lopaca installation canceled'
    fi
    show_problem "$error"
    exit 1
fi

source_dir="$SCRIPT_DIR"
if [[ ! -f "$source_dir/lopaca_main.py" ]]; then
    source_dir="$SCRIPT_DIR/src"
fi
platform_script="$source_dir/lopaca_platforms.py"
if ! error=$(python3 -P "$platform_script" check-desktop 2>&1); then
    if reason=$(python3 -I "$platform_script" can-install-desktop 2>&1); then
        if offer_desktop_install "$error"$'\n\nInstall the required system packages?'; then
            printf '%s\n' 'Installing Lopaca desktop dependencies…' >&2
            if ! error=$(python3 -I "$platform_script" install-desktop 2>&1) ||
                ! error=$(python3 -P "$platform_script" check-desktop 2>&1); then
                show_problem "$error" 'Could not install Lopaca desktop dependencies'
                "$install_check" || exit 1
            fi
        else
            "$install_check" || exit 1
        fi
    else
        show_problem "$error"$'\n\n'"$reason"
        "$install_check" || exit 1
    fi
fi

if "$install_check"; then
    exit 0
fi
exec python3 "$source_dir/lopaca_main.py" "$@"
