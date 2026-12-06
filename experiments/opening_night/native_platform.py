"""Build and open the source-only native demo platform. Never loads a model."""
from pathlib import Path
import os
import plistlib
import subprocess


def main():
    here = Path(__file__).parent.resolve()
    app = here / '.build/OpeningNight.app/Contents'
    binary = app / 'MacOS/OpeningNight'
    binary.parent.mkdir(parents=True, exist_ok=True)
    source = here / 'native_platform.swift'
    if not binary.exists() or source.stat().st_mtime > binary.stat().st_mtime:
        subprocess.run(['swiftc', '-module-cache-path', str(here / '.build/modules'),
                        str(source), '-o', str(binary)], check=True)
    (app / 'Info.plist').write_bytes(plistlib.dumps(dict(
        CFBundleExecutable='OpeningNight', CFBundleIdentifier='local.tinyjarvis.openingnight',
        CFBundleName='Opening Night', CFBundlePackageType='APPL', NSHighResolutionCapable=True)))
    print(f'Opening native source platform: {app.parent}', flush=True)
    os.execv(str(binary), [str(binary)])

if __name__ == '__main__':
    main()
