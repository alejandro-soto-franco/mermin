from pathlib import Path
import argparse
import io, tarfile, tempfile, zipfile
from check_release_artifacts import check_release, check_wheel

PROJECT = """[project]
name="mermin"
requires-python=">=3.11"
dependencies=["numpy>=2.0","polars>=0.20"]
[tool.maturin]
module-name="mermin._native"
python-source="python"
"""
SOURCE = {"__init__.py": b'from ._native import answer\n',
          "pipeline.py": b"def run(): return 42\n",
          "segment.py": b"def segment(): pass\n"}
META = b"Metadata-Version: 2.1\nName: mermin\nVersion: 0.5.0\nRequires-Python: >=3.11\nRequires-Dist: numpy>=2.0\nRequires-Dist: polars>=0.20\n"

def wheel(path, mode="good"):
    with zipfile.ZipFile(path, "w") as f:
        for n, b in SOURCE.items():
            if mode == "missing" and n == "pipeline.py":
                continue
            f.writestr("mermin/"+n, b"generated\n" if mode == "changed" and n == "__init__.py" else b)
        if mode != "native":
            f.writestr("mermin/_native.cpython-313-x86_64-linux-gnu.so", b"fixture")
        f.writestr("mermin-0.5.0.dist-info/METADATA", META.replace(b"Requires-Dist: polars>=0.20\n",b"") if mode == "requirement" else META)

def sdist(path, mode="good"):
    with tarfile.open(path, "w:gz") as archive:
        files = {"pyproject.toml":PROJECT.encode(), **{"python/mermin/"+n:b for n,b in SOURCE.items()}}
        if mode == "missing":
            del files["python/mermin/pipeline.py"]
        for n,b in files.items():
            info=tarfile.TarInfo("mermin-0.5.0/"+n); info.size=len(b)
            archive.addfile(info,io.BytesIO(b))

def main(historical_wheel: Path | None = None):
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        source=repo/"python/mermin"; source.mkdir(parents=True)
        for n,b in SOURCE.items(): (source/n).write_bytes(b)
        p=repo/"mermin-py"; p.mkdir(); (p/"pyproject.toml").write_text(PROJECT)
        dist=repo/"dist"; dist.mkdir()
        w=dist/"mermin-0.5.0-cp313-cp313-linux_x86_64.whl"; s=dist/"mermin-0.5.0.tar.gz"
        wheel(w); sdist(s); check_release(repo,dist)
        print("PASS complete synthetic wheel/sdist")
        for mode in ("missing","changed","native","requirement"):
            wheel(w,mode)
            try: check_release(repo,dist)
            except ValueError as err: print(f"PASS rejected {mode}: {err}")
            else: raise AssertionError(f"gate accepted malformed fixture {mode}")
        wheel(w); sdist(s,"missing")
        try: check_release(repo,dist)
        except ValueError as err: print(f"PASS rejected incomplete sdist: {err}")
        else: raise AssertionError("gate accepted incomplete sdist")
    # Optional real local historical wheel sample — no external access.
    real=historical_wheel
    if real is not None:
        if not real.is_file():
            raise FileNotFoundError(real)
        from check_release_artifacts import package_source
        import tomllib
        repo=Path(__file__).resolve().parents[1]
        try: check_wheel(real, package_source(repo), tomllib.loads((repo/"mermin-py/pyproject.toml").read_text())["project"])
        except ValueError as err: print("PASS rejected actual local historical native-only wheel:",err)
        else: raise AssertionError("gate accepted historical native-only wheel")

if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Synthetic release archive gate acceptance tests")
    parser.add_argument("--historical-wheel", type=Path, default=None)
    main(parser.parse_args().historical_wheel)
