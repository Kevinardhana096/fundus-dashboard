"""Private storage for the five original A4 checkpoints."""
import argparse
import getpass
import hashlib
import os
from pathlib import Path

HUB = "https://huggingface.co"
HASHES = (
    "150e8294d8b355cc296265ab6316d42b14e5e455a8df01f5f954e7e05db1acd1",
    "77829a9fbd5bacf784d440e6a6681c826810501f5a694242a32696803dcf57e8",
    "b46d94d726f86746cb4c5b053a07a4b06e4a93b155965bcd575884ffa58099ff",
    "df0fa1aee774f597ece3d69aa78abb82ac1d5f0c56bf309f752096cc43a33113",
    "40e5a98fd1795e6f99dfc5d4473c23dab3f832f44bad9ab55a21cfcb9d0d6d52",
)
NAMES = tuple(f"fold_{i}/best.pt" for i in range(5))


def verify(path, i):
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != HASHES[i]:
            raise ValueError(f"SHA-256 tidak sesuai untuk fold {i}.")


def private_model(repo, token, revision=None):
    from huggingface_hub import HfApi
    if not token or not repo or repo.count("/") != 1:
        raise ValueError("Periksa nama repositori dan token.")
    api = HfApi(endpoint=HUB, token=token)
    info = api.model_info(repo, revision=revision)
    if info.private is not True or info.id.lower() != repo.lower():
        raise ValueError("Repositori harus privat dan sesuai dengan nama yang diberikan.")
    return api, info


def download(repo, token, revision):
    from huggingface_hub import hf_hub_download
    if not revision:
        raise ValueError("Versi model belum ditentukan.")
    _, info = private_model(repo, token, revision)
    if revision != info.sha:
        raise ValueError("Gunakan ID commit lengkap dari unggahan.")
    paths = []
    for i, name in enumerate(NAMES):
        path = Path(hf_hub_download(repo, name, revision=info.sha, token=token, endpoint=HUB))
        verify(path, i)
        paths.append(path)
    return paths


def upload(directory, repo):
    from huggingface_hub import CommitOperationAdd
    for i, name in enumerate(NAMES):
        verify(directory / name, i)
    print("Lima berkas sesuai. Tujuan:", repo)
    token = getpass.getpass("Token tulis Hugging Face (tersembunyi): ").strip()
    api, info = private_model(repo, token)
    if any(item.rfilename in NAMES for item in info.siblings or ()):
        raise ValueError("Tujuan sudah memuat checkpoint. Gunakan repo privat baru.")
    operations = [CommitOperationAdd(path_in_repo=n, path_or_fileobj=directory / n) for n in NAMES]
    commit = api.create_commit(repo_id=repo, operations=operations,
                               commit_message="Lima checkpoint A4", parent_commit=info.sha)
    _, saved = private_model(repo, token, commit.oid)
    if not set(NAMES).issubset({item.rfilename for item in saved.siblings or ()}):
        raise RuntimeError("Unggahan belum lengkap.")
    print("Unggahan privat terverifikasi. Salin ke Streamlit Secrets dan isi token BACA.")
    print(f'[a4]\nrepo_id = "{repo}"\nrevision = "{commit.oid}"\ntoken = "GANTI_DENGAN_TOKEN_BACA"')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="nama-pengguna/fundus-a4-weights")
    parser.add_argument("--weights", type=Path, default=os.getenv("A4_WEIGHTS") or "weights")
    args = parser.parse_args()
    try:
        upload(args.weights, args.repo)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from None
    except Exception as exc:
        raise SystemExit(f"Gagal ({type(exc).__name__}). Periksa koneksi, izin token dan repo privat.") from None
