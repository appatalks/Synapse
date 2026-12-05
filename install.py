#!/usr/bin/env python3
"""Install SYNAPSE per-user; never install drivers or download model weights."""

import argparse
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile

from synapse_app.updates import download, install_archive, latest_release, release_archive, validate_archive, version_key


WINDOWS_BACKEND_RELEASE = "b12969"
WINDOWS_BACKEND_HASHES = {
    ("cpu", "x64"): "c0a96cbe0db84bcaf9f7cd3d45b564320a33b5cfb44f3ddd258faa57fb0fe0e7",
    ("cpu", "arm64"): "904ac36a348feb6d2be5f3c58b0251d37fd3245f6ef18e658499cf8841952df5",
    ("vulkan", "x64"): "3fee05b4c7123a20a4a4c314b117ad87c31191565ed5baf84af90ee0766a344f",
    ("vulkan", "arm64"): "514c6317389c76a98ad3fdfe5c194c98fbe3f8b6fc41c222fb7af1fa5b3381d6",
    ("cuda-13.5", "x64"): "47f40ffa82e8cff8ce8f9d05e98662485ce3c4a6ebe780e7931e4827509af07b",
    ("cuda-13.5", "arm64"): "287c72b2f9a0458470e65eadd002f38804535a8b829d0b8e220fe317b6f3faba",
}
WINDOWS_CUDA_RUNTIME_HASHES = {
    "x64": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
    "arm64": "f89e7b2457f627d052dd99f42205ddfd01964454809754cdc649cffc74320dca",
}

UNIX_BACKEND_HASHES = {
    ("linux", "cpu", "x64"): "12681bb29e1691d88f2687f7aaed3fae4a22195fa47c395335b12ec57c0dec86",
    ("linux", "cpu", "arm64"): "fb1c8c29ffc6c9caa23ada6b3c0263179e74f49a79f6332195ac2c9a6e159a0a",
    ("linux", "vulkan", "x64"): "0c2a4668bb8d1dc2cf968796620966e73faaae23dc652b279cc718fa538e3da0",
    ("linux", "vulkan", "arm64"): "26d20d0bbfa1b2cd758107dbf92551f497f7e2247d4245daa0ac30530e594b0f",
    ("linux", "cuda-12.8", "x64"): "f99de6cc7da105eb0d2fecdde6d203f9f9a5aa8304fdeb2e2e08d7e4b290edc6",
    ("darwin", "cpu", "x64"): "4f721762584e9b7d237e82dbec634aad57b80c05ac9723948316ad5f413c3185",
    ("darwin", "cpu", "arm64"): "e0cc727cd259ab9d6019c42fac923bada1ea6b99399922ee80b0ade3f4ed61f9",
}
UNIX_CUDA_RUNTIME_SHA = "0e17a31a933d76ab555ac1c825760a7d821759755048755f501f0495a0b6cabd"


def backend_version_verified(output):
    return bool(re.search(r"(?m)^version:\s*(?:12969\b|\S+\s+\(build 12969,\s*commit 74e7f44[0-9a-f]*\))", output))


def standard_backend_variant():
    if sys.platform == "linux" and platform.machine().lower() in ("x86_64", "amd64") and shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout.strip():
            return "cuda-12.8"
    return "cpu"


def extract_backend_tar(body, root):
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
        entries = archive.getmembers()
        if len(entries) > 512 or sum(entry.size for entry in entries) > 2 * 1024**3:
            raise ValueError("Backend archive is unexpectedly large.")
        seen = set()
        for entry in entries:
            relative = entry.name.rstrip("/")
            parts = relative.split("/")
            if (not relative or any(part in ("", ".", "..") for part in parts) or
                    "\\" in relative or not (root / relative).resolve().is_relative_to(root.resolve()) or
                    relative in seen or not (entry.isfile() or entry.isdir() or entry.issym() or entry.islnk())):
                raise ValueError("Unsafe or duplicate backend archive path.")
            seen.add(relative)
            if entry.issym() or entry.islnk():
                target = (Path(relative).parent / entry.linkname if entry.issym() else Path(entry.linkname))
                if (Path(entry.linkname).is_absolute() or "\\" in entry.linkname or
                        not (root / target).resolve().is_relative_to(root.resolve())):
                    raise ValueError("Unsafe backend archive link.")
        # Materialize safe internal links as regular files; no installed symlinks.
        for entry in entries:
            destination = root / entry.name
            if entry.isdir():
                destination.mkdir(parents=True, exist_ok=True)
                continue
            try:
                source = archive.extractfile(entry)
            except (KeyError, tarfile.TarError) as error:
                raise ValueError("Backend archive link does not resolve to file content.") from error
            if source is None:
                raise ValueError("Backend archive entry has no file content.")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source, destination.open("xb") as output:
                shutil.copyfileobj(source, output)
            destination.chmod(0o755 if entry.mode & 0o111 else 0o644)


def install_unix_backend(directory, variant):
    architecture = {"x86_64": "x64", "amd64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(platform.machine().lower())
    expected = UNIX_BACKEND_HASHES.get((sys.platform, variant, architecture))
    if expected is None:
        raise ValueError("No pinned prebuilt backend for this platform and selection; supply --llama-server.")
    system = "macos" if sys.platform == "darwin" else "ubuntu"
    suffix = "" if variant == "cpu" else f"-{variant}"
    name = f"llama-{WINDOWS_BACKEND_RELEASE}-bin-{system}{suffix}-{architecture}.tar.gz"
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{WINDOWS_BACKEND_RELEASE}/"
    print(f"Downloading verified {name}; no compiler, drivers or model downloads.", flush=True)
    body = download(base + name, 256 * 1024**2)
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError("Backend checksum verification failed. Nothing was installed.")
    if directory.is_symlink():
        raise ValueError("Refusing a symlinked backend installation directory.")
    root = Path(tempfile.mkdtemp(prefix=f"llama-{WINDOWS_BACKEND_RELEASE}-{variant}-", dir=directory))
    installed = False
    try:
        extract_backend_tar(body, root)
        servers = list(root.rglob("llama-server"))
        if len(servers) != 1:
            raise ValueError("Backend archive must contain exactly one llama-server.")
        executable = servers[0]
        if variant == "cuda-12.8":
            runtime = f"cudart-llama-{WINDOWS_BACKEND_RELEASE}-bin-ubuntu-cuda-12.8-x64.tar.gz"
            print("Downloading matching CUDA runtime libraries (about 567 MiB).", flush=True)
            body = download(base + runtime, 640 * 1024**2)
            if hashlib.sha256(body).hexdigest() != UNIX_CUDA_RUNTIME_SHA:
                raise ValueError("CUDA runtime checksum verification failed.")
            runtime_root = root / "cuda-runtime"
            runtime_root.mkdir()
            extract_backend_tar(body, runtime_root)
            libraries = [p for p in runtime_root.rglob("*") if p.is_file() and ".so" in p.name]
            if not libraries:
                raise ValueError("CUDA runtime archive has no shared libraries.")
            for library in libraries:
                destination = executable.parent / library.name
                if destination.exists():
                    if destination.read_bytes() != library.read_bytes():
                        raise ValueError("CUDA runtime conflicts with backend library.")
                else:
                    shutil.copy2(library, destination)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_", "LD_", "DYLD_"))}
        environment["LD_LIBRARY_PATH"] = str(executable.parent)
        for option in ("--version", "--help", "--list-devices"):
            result = subprocess.run([str(executable), option], cwd=executable.parent, env=environment,
                                    capture_output=True, text=True, errors="replace", timeout=30)
            output = result.stdout + result.stderr
            valid = (backend_version_verified(output) if option == "--version" else
                     all(flag in output for flag in ("--model", "--host", "--port")) if option == "--help" else
                     variant == "cpu" or bool(re.search(r"(?m)^\s*(CUDA|Vulkan)\d+:", output)))
            if result.returncode or not valid:
                raise ValueError("Prebuilt backend startup check failed; no fallback selected. "
                                 "Check OS/runtime and GPU driver compatibility, or supply --llama-server.\n" + output[-2000:])
        if sys.platform == "linux":
            launcher = executable.parent / "synapse-llama-server"
            launcher.write_text("#!/usr/bin/env bash\nset -euo pipefail\nexport LD_LIBRARY_PATH=" +
                                shlex.quote(str(executable.parent)) + "\nexec " + shlex.quote(str(executable)) + ' "$@"\n')
            launcher.chmod(0o755)
            executable = launcher
        installed = True
        print(f"Verified Qwen4-capable standard backend installed at {executable}")
        return str(executable)
    except tarfile.TarError as error:
        raise ValueError("Backend TAR archive is invalid or corrupt.") from error
    finally:
        if not installed:
            shutil.rmtree(root)


WINDOWS_PATH_VALUE = r"""
function Get-SynapseUserPath {
    param([string]$Previous, [string]$Directory)
    $found = @($Previous -split ';' | Where-Object {
        [Environment]::ExpandEnvironmentVariables($_).Trim().TrimEnd('\') -ieq $Directory.TrimEnd('\')
    }).Count -gt 0
    if ($found) { return $Previous }
    if ($Previous) { return $Previous.TrimEnd(';') + ';' + $Directory }
    return $Directory
}
"""

WINDOWS_INTEGRATION = WINDOWS_PATH_VALUE + r"""
$ErrorActionPreference = 'Stop'
$settings = $env:SYNAPSE_INSTALL_SETTINGS | ConvertFrom-Json
if ($settings.shortcuts) {
    $folders = $settings.shortcut_dirs
    if ($null -eq $folders) {
        $folders = @([Environment]::GetFolderPath('DesktopDirectory'),
                     [Environment]::GetFolderPath('Programs'))
    }
    $shell = New-Object -ComObject WScript.Shell
    foreach ($folder in $folders) {
        if (-not $folder) { throw 'Windows did not provide a shortcut folder.' }
        $path = Join-Path $folder 'SYNAPSE.lnk'
        $shortcut = $shell.CreateShortcut($path)
        if ((Test-Path -LiteralPath $path) -and $shortcut.Description -ne 'SYNAPSE managed launcher') {
            throw "Refusing to replace an unrelated shortcut: $path"
        }
    }
    foreach ($folder in $folders) {
        [IO.Directory]::CreateDirectory($folder) | Out-Null
        $shortcut = $shell.CreateShortcut((Join-Path $folder 'SYNAPSE.lnk'))
        $shortcut.TargetPath = $settings.executable
        $shortcut.Arguments = $settings.arguments
        $shortcut.WorkingDirectory = $settings.directory
        $shortcut.Description = 'SYNAPSE managed launcher'
        $shortcut.IconLocation = $settings.icon + ',0'
        $shortcut.Save()
    }
}
if ($settings.add_path) {
    $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')
    try {
        $previous = $key.GetValue('Path', '', 'DoNotExpandEnvironmentNames')
        $kind = if ($key.GetValueNames() -contains 'Path') { $key.GetValueKind('Path') } else { 'ExpandString' }
        $updated = Get-SynapseUserPath $previous $settings.launcher_dir
        if ($updated -ne $previous) { $key.SetValue('Path', $updated, $kind) }
    } finally { $key.Dispose() }
    if ($updated -ne $previous) {
        Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace SynapseInstall {
    public static class EnvironmentChange {
        [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
        public static extern IntPtr SendMessageTimeoutW(IntPtr window, uint message,
            UIntPtr param, string text, uint flags, uint timeout, out UIntPtr result);
    }
}
'@
        $result = [UIntPtr]::Zero
        [SynapseInstall.EnvironmentChange]::SendMessageTimeoutW([IntPtr]0xffff, 0x1a,
            [UIntPtr]::Zero, 'Environment', 2, 5000, [ref]$result) | Out-Null
    }
}
"""


def windows_integration(launcher_dir, command, shortcuts=True, add_path=True, shortcut_dirs=None):
    icon = launcher_dir.parent / "SYNAPSE.ico"
    if shortcuts:
        if icon.is_symlink():
            raise ValueError("Refusing a symlinked shortcut icon.")
        shutil.copyfile(Path(__file__).parent / "synapse_app/web/icon.ico", icon)
    settings = {"launcher_dir": str(launcher_dir), "directory": str(launcher_dir.parent),
                "executable": command[0], "arguments": subprocess.list2cmdline(command[1:]),
                "icon": str(icon),
                "shortcuts": shortcuts, "add_path": add_path,
                "shortcut_dirs": [str(folder) for folder in shortcut_dirs] if shortcut_dirs is not None else None}
    environment = {**os.environ, "SYNAPSE_INSTALL_SETTINGS": json.dumps(settings)}
    subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", WINDOWS_INTEGRATION],
                   env=environment, check=True)


def windows_command(arguments):
    quoted = []
    for argument in arguments:
        value = str(argument)
        if any(character in value for character in ('"', "\r", "\n")):
            raise ValueError("Windows launcher arguments cannot contain quotes or newlines")
        value = value.replace("%", "%%")
        trailing = len(value) - len(value.rstrip("\\"))
        quoted.append('"' + value + "\\" * trailing + '"')
    return " ".join(quoted)


def extract_backend_archive(body, root):
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        entries = archive.infolist()
        if len(entries) > 512 or sum(entry.file_size for entry in entries) > 1024 * 1024 * 1024:
            raise ValueError("Backend archive is unexpectedly large.")
        seen = set()
        for entry in entries:
            relative = entry.filename.replace("\\", "/").rstrip("/")
            parts = relative.split("/")
            destination = root / relative
            if (not relative or any(part in ("", ".", "..") or ":" in part or
                                    part.rstrip(" .") != part or Path(part).is_reserved() for part in parts) or
                    not destination.resolve().is_relative_to(root.resolve()) or
                    stat.S_ISLNK(entry.external_attr >> 16) or relative.casefold() in seen):
                raise ValueError("Unsafe or duplicate backend archive path.")
            seen.add(relative.casefold())
        for entry in entries:
            destination = root / entry.filename.replace("\\", "/")
            if entry.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    if not destination.is_file() or destination.read_bytes() != archive.read(entry):
                        raise ValueError("Backend packages contain conflicting files.")
                    continue
                with archive.open(entry) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output)


def install_windows_backend(directory, variant):
    machine = os.environ.get("PROCESSOR_ARCHITEW6432", platform.machine()).lower()
    architecture = {"amd64": "x64", "x86_64": "x64", "arm64": "arm64", "aarch64": "arm64"}.get(machine)
    expected = WINDOWS_BACKEND_HASHES.get((variant, architecture))
    if sys.platform != "win32" or expected is None:
        raise ValueError("Automatic backend installation supports only x64/ARM64 Windows CPU, Vulkan or CUDA builds.")
    name = f"llama-{WINDOWS_BACKEND_RELEASE}-bin-win-{variant}-{architecture}.zip"
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{WINDOWS_BACKEND_RELEASE}/{name}"
    print(f"Downloading {name} from ggml-org/llama.cpp...", flush=True)
    body = download(url, (256 if variant == "cuda-13.5" else 128) * 1024 * 1024)
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError("llama.cpp backend checksum verification failed. Nothing was installed.")
    if directory.is_symlink():
        raise ValueError("Refusing a symlinked backend installation directory.")
    root = Path(tempfile.mkdtemp(prefix=f"llama-{WINDOWS_BACKEND_RELEASE}-{variant}-", dir=directory))
    installed = False
    try:
        extract_backend_archive(body, root)
        servers = list(root.rglob("llama-server.exe"))
        if len(servers) != 1:
            raise ValueError("Backend archive must contain exactly one llama-server.exe.")
        executable = servers[0]
        if variant == "cuda-13.5":
            runtime_name = f"cudart-llama-bin-win-cuda-13.5-{architecture}.zip"
            print(f"Downloading matching CUDA runtime DLLs: {runtime_name}", flush=True)
            body = download(f"https://github.com/ggml-org/llama.cpp/releases/download/{WINDOWS_BACKEND_RELEASE}/{runtime_name}",
                            512 * 1024 * 1024)
            if hashlib.sha256(body).hexdigest() != WINDOWS_CUDA_RUNTIME_HASHES[architecture]:
                raise ValueError("CUDA runtime checksum verification failed. Nothing was installed.")
            runtime_root = root / "cuda-runtime"
            runtime_root.mkdir()
            extract_backend_archive(body, runtime_root)
            libraries = [path for path in runtime_root.rglob("*") if path.is_file() and path.suffix.lower() == ".dll"]
            if not libraries:
                raise ValueError("CUDA runtime package did not contain DLLs.")
            for library in libraries:
                destination = executable.parent / library.name
                if destination.exists():
                    if destination.read_bytes() != library.read_bytes():
                        raise ValueError("CUDA runtime package conflicts with a backend DLL.")
                else:
                    library.replace(destination)
        environment = {key: value for key, value in os.environ.items()
                       if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_"))}
        for option in ("--version", "--help"):
            result = subprocess.run([str(executable), option], cwd=executable.parent, env=environment,
                                    capture_output=True, text=True, errors="replace", timeout=30)
            output = result.stdout + result.stderr
            valid = (backend_version_verified(output)
                     if option == "--version" else
                     all(flag in output for flag in ("--model", "--host", "--port")))
            if result.returncode != 0 or not valid:
                raise ValueError("The downloaded llama-server.exe could not pass its startup checks.\n"
                                 "Check Windows security, required Visual C++ runtime and existing GPU drivers.\n"
                                 + output[-2000:])
        if variant == "cuda-13.5":
            result = subprocess.run([str(executable), "--list-devices"], cwd=executable.parent, env=environment,
                                    capture_output=True, text=True, errors="replace", timeout=30)
            if result.returncode != 0 or not re.search(r"(?m)^\s*CUDA\d+:", result.stdout + result.stderr):
                raise ValueError("CUDA backend did not detect a usable CUDA GPU. No CPU fallback was selected.\n"
                                 "Check the existing NVIDIA driver and GPU compatibility.\n" +
                                 (result.stdout + result.stderr)[-2000:])
        installed = True
        print(f"Verified llama.cpp {WINDOWS_BACKEND_RELEASE} ({variant}) installed at {executable}")
        return str(executable)
    except zipfile.BadZipFile as error:
        raise ValueError("The backend ZIP is invalid or corrupt.") from error
    finally:
        if not installed:
            shutil.rmtree(root)


def select_backend(value, package, interactive=True, directory=None, switch=False):
    resolved = shutil.which(value)
    if resolved and not switch:
        return resolved
    if sys.platform != "win32":
        if switch:
            raise ValueError("Interactive backend switching is Windows-only; use --llama-server for an existing backend.")
        if interactive and value == "llama-server" and sys.platform in ("linux", "darwin"):
            variant = standard_backend_variant()
            print(f"Suggested backend: {variant} ({'about 786 MiB' if variant == 'cuda-12.8' else 'about 12-23 MiB'} download).")
            if confirm_unix("Download a verified Qwen4-capable standard backend? No drivers or models. [y/N] ",
                            "--standard-backend auto"):
                return install_unix_backend(directory or package.parent, variant)
        return value
    if switch and (not interactive or not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise ValueError("--switch-backend requires an interactive Windows terminal.")
    if value == "llama-server" and not switch:
        for search_directory in (package.parent, Path(__file__).parent):
            candidate = search_directory / "llama-server.exe"
            if candidate.is_file():
                return str(candidate.resolve())
    if switch:
        print(f"Current backend: {resolved or value}\nExisting backend files will be kept; cancel to retain this path.")
    else:
        print("SYNAPSE needs llama.cpp's llama-server.exe, not Ollama.")
    if interactive and sys.stdin.isatty() and sys.stdout.isatty():
        destination = directory or package.parent
        print(f"Automatic setup can download verified official llama.cpp {WINDOWS_BACKEND_RELEASE}\n"
              f"into a new private folder under {destination}.\n"
              "No existing backend, drivers, system packages or model weights will be changed.")
        if input("Auto-install llama-server.exe and configure SYNAPSE? [y/N]: ").strip().lower() in ("y", "yes"):
            print("1. CPU (default; no GPU driver required)\n"
                  "2. GPU via Vulkan (requires an existing Vulkan-capable GPU driver)\n"
                  "3. NVIDIA CUDA 13.5 (requires a compatible NVIDIA GPU/driver; matching runtime DLLs included)")
            print("CUDA x64 downloads about 631 MiB. No driver or system CUDA toolkit is installed.")
            while True:
                variant = input("Choose backend [1/2/3, Enter for CPU]: ").strip()
                if variant in ("", "1", "2", "3"):
                    break
                print("Please choose 1, 2 or 3.")
            try:
                return install_windows_backend(destination, {"2": "vulkan", "3": "cuda-13.5"}.get(variant, "cpu"))
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                print(f"Automatic backend setup failed: {error}\n"
                      "No fallback backend was selected. Choose an existing backend below or set up later.")
        while True:
            prompt = "Path to llama-server.exe (Enter to keep current backend): " if switch else "Path to llama-server.exe (Enter to set up later): "
            selected = input(prompt).strip().strip('"')
            if not selected:
                break
            candidate = Path(selected).expanduser()
            if candidate.is_dir():
                candidate = candidate / "llama-server.exe"
            if candidate.name.lower() == "llama-server.exe" and candidate.is_file():
                return str(candidate.resolve())
            print("That location does not contain llama-server.exe. Please try again.")
        print("For manual setup, extract a Windows llama.cpp release from\n"
                    "https://github.com/ggml-org/llama.cpp/releases with all its DLLs beside llama-server.exe.")
    return value


def confirm_unix(prompt, option):
    try:
        with open("/dev/tty", "r", encoding="utf-8") as terminal_input, \
                open("/dev/tty", "w", encoding="utf-8") as terminal_output:
            terminal_output.write(prompt)
            terminal_output.flush()
            return terminal_input.readline().strip().lower() in ("y", "yes")
    except OSError as error:
        print(f"Cannot offer optional setup without an interactive terminal: {error}\n"
              f"Rerun with {option} to request it explicitly.")
        return False


def confirm_pi():
    prompt = ("Optional Pi coding agent: reuse an existing Pi, or download a verified standalone build.\n"
              "This adds a Synapse provider to Pi's user configuration; credentials and existing defaults are preserved.\n"
              "Pi can edit files and run commands with your user permissions; it is not a sandbox.\n"
              "Install/configure Pi for SYNAPSE? [y/N]: ")
    if sys.platform != "win32":
        return confirm_unix(prompt, "--with-pi")
    if sys.stdin.isatty() and sys.stdout.isatty():
        return input(prompt).strip().lower() in ("y", "yes")
    return False


def require_pi_support(directory):
    result = subprocess.run([sys.executable, str(directory / "SYNAPSE.pyz"), "--help"],
                            capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise ValueError("The installed SYNAPSE app could not report its Pi capabilities: " +
                         (result.stderr or result.stdout)[-2000:])
    if "--configure-pi" not in result.stdout or "--check-pi" not in result.stdout:
        raise ValueError("The installed SYNAPSE release does not support this Pi integration. "
                         "Install a compatible release or explicitly build a source preview and use --local-package.")


def is_managed_launcher(path, marker):
    if path.is_symlink() or not path.is_file():
        return False
    with path.open("rb") as stream:
        return marker.encode("ascii") in stream.read(256)


def write_pi_launcher(path, text):
    descriptor, name = tempfile.mkstemp(prefix=".synapse-pi-launcher-", dir=path.parent)
    staged = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(text)
        staged.chmod(0o755)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def setup_pi(directory, launcher_dir, receipt):
    from synapse_app import pi_setup
    require_pi_support(directory)
    launcher = launcher_dir / ("synapse-pi.cmd" if sys.platform == "win32" else "synapse-pi")
    plain_launcher = launcher_dir / ("pi.cmd" if sys.platform == "win32" else "pi")
    marker = "# SYNAPSE managed Pi launcher"
    plain_marker = "# SYNAPSE managed plain Pi launcher"
    if launcher.is_symlink() or launcher.exists() and not is_managed_launcher(launcher, marker):
        raise ValueError("The synapse-pi launcher belongs to another program; it was not replaced.")
    plain_managed = is_managed_launcher(plain_launcher, plain_marker)
    path_pi = shutil.which("pi")
    managed_on_path = (path_pi is not None and plain_managed and
                       Path(path_pi).resolve() == plain_launcher.resolve())
    create_plain = path_pi is None or managed_on_path or plain_managed
    if create_plain and (plain_launcher.is_symlink() or
                         plain_launcher.exists() and not plain_managed):
        raise ValueError("The pi launcher path belongs to another program; it was not replaced.")
    if create_plain and sys.platform == "win32":
        for suffix in (".exe", ".bat", ".com"):
            candidate = launcher_dir / ("pi" + suffix)
            if candidate.exists() or candidate.is_symlink():
                raise ValueError(f"Refusing to shadow the existing Pi command: {candidate}")
    executable = pi_setup.existing_pi()
    if executable and plain_managed and Path(executable).resolve() == plain_launcher.resolve():
        executable = None
    if executable is None:
        saved = receipt.get("pi_executable")
        if (isinstance(saved, str) and Path(saved).is_file() and
                Path(saved).resolve() != plain_launcher.resolve()):
            executable = saved
    if executable is None:
        executable = pi_setup.install_pi(directory)
    else:
        print("Reusing the existing Pi installation; no replacement or update.")
    check = [sys.executable, str(directory / "SYNAPSE.pyz"), "--check-pi"]
    pi_command = [executable, "--model", "synapse/local-model"]
    if sys.platform == "win32":
        pi_command += ["--tools", "-bash,+powershell"]
        command = "call " if Path(executable).suffix.lower() in (".cmd", ".bat") else ""
        text = ("@rem # SYNAPSE managed Pi launcher\n@chcp 65001 >nul\n@setlocal DisableDelayedExpansion\n@" +
                windows_command(check) + "\n@if errorlevel 1 exit /b 1\n@" +
                command + windows_command(pi_command) + " %*\n")
        plain_text = ("@rem # SYNAPSE managed plain Pi launcher\n@setlocal DisableDelayedExpansion\n@" +
                      command + windows_command([executable]) + " %*\n")
    else:
        text = ("#!/usr/bin/env bash\n# SYNAPSE managed Pi launcher\n" + shlex.join(check) +
                " || exit $?\nexec " + shlex.join(pi_command) + ' "$@"\n')
        plain_text = ("#!/usr/bin/env bash\n# SYNAPSE managed plain Pi launcher\nexec " +
                      shlex.join([executable]) + ' "$@"\n')
    if create_plain:
        write_pi_launcher(plain_launcher, plain_text)
    write_pi_launcher(launcher, text)
    receipt["pi_executable"] = executable
    pi_setup.write_config(directory / "install.json", receipt)
    try:
        context = pi_setup.loaded_context()
    except (OSError, ValueError, http.client.HTTPException) as error:
        print(f"Pi installed, but model context is unavailable: {error}\n"
              "Load a model with at least 8192 context tokens, then run synapse --configure-pi.")
    else:
        config = pi_setup.configure_pi(context=context)
        print(f"Pi configured in {config}.")
    if create_plain:
        print(f"Start Pi with {plain_launcher}; it uses your normal Pi defaults.")
    else:
        print(f"Start Pi with the existing command: {path_pi}")
    print(f"To explicitly select Synapse, use {launcher}; keep a suitably configured model loaded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, help="private installation directory (also puts the launcher in PREFIX/bin)")
    parser.add_argument("--local-package", type=Path, help="install an explicitly supplied local SYNAPSE.pyz without a release download")
    parser.add_argument("--llama-server", help="backend path to save in the launcher")
    parser.add_argument("--standard-backend", choices=("auto", "cpu", "vulkan", "cuda-12.8"),
                        help="consent to download a pinned Linux/macOS standard backend; existing backends are kept")
    parser.add_argument("--switch-backend", action="store_true", help="show Windows backend setup again, retaining the current backend on cancel")
    parser.add_argument("--non-interactive", action="store_true", help="skip interactive backend, acceleration and Pi offers")
    pi_choice = parser.add_mutually_exclusive_group()
    pi_choice.add_argument("--with-pi", action="store_true", help="consent to optional Pi installation and configuration")
    pi_choice.add_argument("--no-pi", action="store_true", help="skip the optional Pi offer")
    parser.add_argument("--windows-integration", action="store_true", help="also register Windows launchers for a custom --prefix")
    parser.add_argument("--no-shortcuts", action="store_true", help="skip Windows Desktop and Start Menu shortcuts")
    parser.add_argument("--no-path", action="store_true", help="do not add the Windows launcher directory to user PATH")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--accelerated", action="store_true", help="set up the experimental Linux/NVIDIA backend")
    choice.add_argument("--no-accelerated", action="store_true", help="do not offer accelerated-backend setup")
    parser.add_argument("--launch", action="store_true", help="open SYNAPSE after installation")
    args = parser.parse_args()
    if args.standard_backend and (sys.platform not in ("linux", "darwin") or args.llama_server or args.accelerated):
        parser.error("--standard-backend requires Linux/macOS and cannot be combined with --llama-server or --accelerated.")
    if args.switch_backend and (sys.platform != "win32" or args.non_interactive or args.llama_server):
        parser.error("--switch-backend requires interactive Windows setup and cannot be combined with --llama-server.")
    windows = sys.platform == "win32"
    default_directory = (Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Programs/SYNAPSE"
                         if windows else Path.home() / ".local/share/synapse")
    directory = (args.prefix or default_directory).expanduser().absolute()
    launcher_dir = directory / "bin" if args.prefix or windows else Path.home() / ".local/bin"
    target = directory / "SYNAPSE.pyz"
    receipt_file = directory / "install.json"
    if directory.is_symlink() or target.is_symlink() or receipt_file.is_symlink():
        parser.error("Refusing a symlinked installation path.")
    if directory.exists() and any(directory.iterdir()) and not receipt_file.is_file():
        parser.error("The installation directory contains unrelated files; choose a new --prefix.")
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if hasattr(os, "getuid") and (directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o022):
        parser.error("Use a private, user-owned installation directory.")
    lock = directory / ".install.lock"
    try:
        with lock.open("x") as stream:
            stream.write(str(os.getpid()))
    except FileExistsError:
        parser.error("Another install may be running. Inspect the existing .install.lock before retrying.")
    staged = None
    try:
        release = None if args.local_package else latest_release()
        if release and version_key(release["version"]) < version_key("0.3.0rc1"):
            print("The public app release predates Qwen4 setup support; using a labeled current-source preview.")
            release = None
        if args.local_package:
            version = validate_archive(args.local_package)
            descriptor, name = tempfile.mkstemp(prefix=".synapse-local-", dir=directory)
            os.close(descriptor)
            staged = Path(name)
            shutil.copyfile(args.local_package, staged)
            print("Installing the explicitly supplied local preview package.")
        elif release:
            staged = release_archive(release, directory)
            version = release["version"]
            print(f"Verified public release v{version}.")
        else:
            print("No public release is available yet. Installing a clearly labeled main-branch preview.")
            with tempfile.TemporaryDirectory(prefix="synapse-preview-") as build:
                subprocess.run([sys.executable, str(Path(__file__).parent / "scripts/build_synapse.py"),
                                "--output", build], check=True)
                version = validate_archive(Path(build) / "SYNAPSE.pyz")
                descriptor, name = tempfile.mkstemp(prefix=".synapse-preview-", dir=directory)
                os.close(descriptor)
                staged = Path(name)
                shutil.copyfile(Path(build) / "SYNAPSE.pyz", staged)
        receipt = {"schema_version": 1, "app": "SYNAPSE", "mode": "managed",
                   "version": version, "channel": "release" if release else "preview"}
        previous = {}
        if receipt_file.exists():
            previous = json.loads(receipt_file.read_text())
            if previous.get("app") != "SYNAPSE" or previous.get("mode") != "managed":
                raise ValueError("Refusing to replace an unrecognized installation.")
            if isinstance(previous.get("pi_executable"), str):
                receipt["pi_executable"] = previous["pi_executable"]
        backend_args = previous.get("backend_args", ["--llama-server", os.environ.get("LLAMA_SERVER", "llama-server")])
        if args.llama_server:
            backend_args = ["--llama-server", args.llama_server]
        if args.standard_backend:
            variant = standard_backend_variant() if args.standard_backend == "auto" else args.standard_backend
            backend_args = ["--llama-server", install_unix_backend(directory, variant), "--execution-mode", "standard"]
        else:
            backend_args[1] = select_backend(backend_args[1], args.local_package or target,
                                             interactive=not args.non_interactive, directory=directory, switch=args.switch_backend)
            if len(backend_args) == 2 and (
                    Path(backend_args[1]).name == "synapse-llama-server" or
                    sys.platform == "darwin" and Path(backend_args[1]).is_relative_to(directory)):
                backend_args += ["--execution-mode", "standard"]
        accelerated = args.accelerated
        if (sys.platform == "linux" and not args.standard_backend and "--execution-mode" not in backend_args and
                not args.no_accelerated and not accelerated and not args.non_interactive):
            accelerated = confirm_unix(
                "Offer experimental Linux/NVIDIA acceleration? Builds native code; no model downloads. [y/N] ",
                "--accelerated")
        if accelerated:
            if sys.platform != "linux":
                raise ValueError("Experimental acceleration is Linux/NVIDIA-only. Standard app execution is cross-platform.")
            legacy = Path.home() / ".local/share/vrambridge/hybrid-profile.json"
            if legacy.is_file():
                from synapse_app.app import read_hybrid_profile
                read_hybrid_profile(legacy)
                print("Reusing the existing verified-format research installation profile; no backend rebuild.")
                backend_args += ["--hybrid-profile", str(legacy)]
            else:
                profile = directory / "backend/hybrid-profile.json"
                subprocess.run([sys.executable, str(Path(__file__).parent / "scripts/setup_acceleration.py"),
                                "--prefix", str(directory / "backend")], check=True)
                backend_args += ["--hybrid-profile", str(profile)]
                backend_args[1] = str(json.loads(profile.read_text())["executable"])
        receipt["backend_args"] = backend_args
        launcher_dir.mkdir(parents=True, exist_ok=True)
        launcher = launcher_dir / ("synapse.cmd" if sys.platform == "win32" else "synapse")
        if launcher.is_symlink() or launcher.exists() and "# SYNAPSE managed launcher" not in launcher.read_text():
            raise ValueError("The launcher path belongs to another program; choose a different --prefix.")
        if target.exists():
            install_archive(staged, target, receipt)
        else:
            os.replace(staged, target)
            with receipt_file.open("x") as stream:
                json.dump(receipt, stream, indent=2)
            receipt_file.chmod(0o600)
        command = [sys.executable, str(target), *backend_args]
        if sys.platform == "win32":
            text = ("@rem # SYNAPSE managed launcher\n@chcp 65001 >nul\n"
                    "@setlocal DisableDelayedExpansion\n@" + windows_command(command) + " %*\n")
        else:
            text = "#!/usr/bin/env bash\n# SYNAPSE managed launcher\nexec " + shlex.join(command) + ' "$@"\n'
        launcher_temp = launcher.with_suffix(".part")
        with launcher_temp.open("x", encoding="utf-8") as stream:
            stream.write(text)
        launcher_temp.chmod(0o755)
        os.replace(launcher_temp, launcher)
        if windows and (not args.prefix or args.windows_integration):
            windows_integration(launcher_dir, command, shortcuts=not args.no_shortcuts, add_path=not args.no_path)
            if not args.no_shortcuts:
                print("Desktop and Start Menu shortcuts created (SYNAPSE).")
            if not args.no_path:
                print("User PATH registered. Open a new terminal and run: synapse")
        print(f"\nSYNAPSE v{version} installed. Run:\n  {launcher}\n")
        if not shutil.which(backend_args[1]) and not accelerated:
            print("A llama-server backend is still required. Rerun this installer with\n"
                  "--llama-server followed by its path to remember it in your launchers.")
        print("Click the version in the sidebar for release details and verified application updates.")
        if args.with_pi or not args.no_pi and not args.non_interactive and confirm_pi():
            try:
                setup_pi(directory, launcher_dir, receipt)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                if args.with_pi:
                    raise ValueError(f"Optional Pi setup failed: {error}\nSYNAPSE remains installed.") from error
                print(f"Optional Pi setup failed: {error}\nSYNAPSE remains installed. Rerun with --with-pi to retry.")
        lock.unlink(missing_ok=True)
        if args.launch:
            subprocess.run(command, check=True)
    finally:
        lock.unlink(missing_ok=True)
        if staged:
            staged.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise SystemExit(f"SYNAPSE installation failed: {error}") from error
