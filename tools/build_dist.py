from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory

def main():
    root = Path(__file__).resolve().parents[1]
    dist = root / 'dist'
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dist) as directory:
        out = Path(directory)
        subprocess.run(['uv', 'build', '--out-dir', str(out)], cwd=root, check=True)
        source, = out.glob('*.tar.gz')
        wheel, = out.glob('*.whl')
        clean = out / 'clean'
        clean.mkdir()
        with tarfile.open(source) as src, tarfile.open(clean / source.name, 'w:gz') as dst:
            for member in src:
                member.uid = member.gid = 0
                member.uname = member.gname = ''
                for key in ('uid', 'gid', 'uname', 'gname'):
                    member.pax_headers.pop(key, None)
                dst.addfile(member, src.extractfile(member) if member.isfile() else None)
        (clean / source.name).replace(dist / source.name)
        wheel.replace(dist / wheel.name)
if __name__ == '__main__':
    main()
