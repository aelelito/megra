#!/usr/bin/env bash
# Download / prepare everything MeGRA loads at run time into ${MEGRA_MODELS} (default: <repository>/models):
#   - the model code repositories at the commits the thesis used, with MeGRA's small patches (third_party/patches)
#   - the checkpoints (SAM 3, SAM 3D Objects and SAM 3D Body are gated: request access on their Hugging Face pages
#     first and log in with `hf auth login` / `huggingface-cli login`)
#   - the torch-hub / Hugging Face caches the models read when they are built (DINOv2, DINOv3, MoGe)
# Run it once, inside the Docker / Apptainer environment (or any environment with git, python and huggingface_hub).
# Idempotent: finished steps are skipped. About 25 GB.
#
#   bash scripts/setup_models.sh
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
M="${MEGRA_MODELS:-$REPO/models}"
PATCHES="$REPO/third_party/patches"
mkdir -p "$M" "$M/sam3" "$M/cache/torch/hub/checkpoints" "$M/cache/huggingface"
# keep the Hugging Face login (its token file) when HF_HOME is redirected to the models folder
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-${HF_HOME:-$HOME/.cache/huggingface}/token}"
export HF_HOME="$M/cache/huggingface" TORCH_HOME="$M/cache/torch"
echo "MEGRA_MODELS = $M"

clone() {   # clone <url> <dir> <commit> [patch]; done = marker file (an interrupted clone is redone)
    local url=$1 dir=$M/$2 commit=$3 patch=${4:-}
    if [ -f "$dir/.megra_setup_done" ]; then
        echo "  $2: already there"
        return
    fi
    [ -d "$dir/.git" ] || git clone --quiet "$url" "$dir"
    git -C "$dir" fetch --quiet origin "$commit" 2>/dev/null || true
    git -C "$dir" checkout --quiet --force "$commit"
    git -C "$dir" reset --quiet --hard "$commit"
    if [ -n "$patch" ]; then git -C "$dir" apply "$PATCHES/$patch"; fi
    echo "$commit${patch:+ + $patch}" > "$dir/.megra_setup_done"
    echo "  cloned $2 @ ${commit:0:7}${patch:+ (+ $patch)}"
}

hf_get() {  # hf_get <repo_id> <revision> <local_dir> [file ...]
    python - "$@" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError
repo, rev, out, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
try:
    if files:
        for f in files:
            hf_hub_download(repo, f, revision=rev, local_dir=out)
    else:
        snapshot_download(repo, revision=rev, local_dir=out)
except GatedRepoError:
    sys.exit(f'  ERROR: no access to the gated model {repo}. Request access on https://huggingface.co/{repo} and log in '
             f'(hf auth login, or HF_TOKEN), see README section 5; then rerun this script (finished steps are skipped).')
print(f'  {repo} @ {rev[:7]} -> {out}')
PY
}

echo "[1/6] model code"
clone https://github.com/facebookresearch/sam-3d-objects.git sam-3d-objects f91db411c50efee93d8db7aeb323885650f6f722 sam-3d-objects.patch
clone https://github.com/facebookresearch/sam-3d-body.git    sam-3d-body    b5c765a0d89d789985e186d396315e7590887b94 sam-3d-body.patch
clone https://github.com/aigc3d/LDCM.git                     LDCM           9128cb9d7d67d03e7f83131bd9985ac34a7eee23 LDCM.patch
clone https://github.com/TedLentsch/TerraSeg.git             TerraSeg       7a8df87b81d726f15be377ba08992bc1d8b5b6fe

echo "[2/6] LDCM's utils3d (a newer utils3d than SAM 3D's, renamed to ldcm_utils3d so that both can be imported)"
if [ ! -f "$M/ldcm_utils3d_vendor/ldcm_utils3d/__init__.py" ]; then
    # git clone + rename (pip --target fails on storage that refuses chmod, e.g. some cluster file systems)
    rm -rf "$M/ldcm_utils3d_vendor"
    git clone --quiet https://github.com/EasternJournalist/utils3d.git "$M/ldcm_utils3d_vendor/src"
    git -C "$M/ldcm_utils3d_vendor/src" checkout --quiet 3fab839f0be9931dac7c8488eb0e1600c236e183
    mv "$M/ldcm_utils3d_vendor/src/utils3d" "$M/ldcm_utils3d_vendor/ldcm_utils3d"     # a rename: no chmod needed
    rm -rf "$M/ldcm_utils3d_vendor/src"
    echo "  utils3d @ 3fab839 -> ldcm_utils3d_vendor/ldcm_utils3d"
fi

echo "[3/6] open checkpoints (LDCM, MoGe-2, TerraSeg, CLIP vocabulary)"
[ -s "$M/sam3/bpe_simple_vocab_16e6.txt.gz" ] || { wget -q -O "$M/sam3/bpe.part" \
    https://github.com/openai/CLIP/raw/main/clip/bpe_simple_vocab_16e6.txt.gz && mv "$M/sam3/bpe.part" "$M/sam3/bpe_simple_vocab_16e6.txt.gz"; }
[ -f "$M/LDCM/checkpoints/LDCM/ldcm.pt" ] || hf_get pkqbajng/LDCM ffd7761e902f056508502167a485c9138e8378b7 "$M/LDCM/checkpoints/LDCM" ldcm.pt
[ -f "$M/LDCM/checkpoints/moge-2-vits-normal/model.pt" ] || \
    hf_get microsoft/moge-2-vits-normal 3e105a1bb4e1b8e432f7533703854b9397fd8905 "$M/LDCM/checkpoints/moge-2-vits-normal" model.pt   # was Ruicheng/..., same file
[ -f "$M/TerraSeg/checkpoints/terraseg_s.pth" ] || hf_get TedLentsch/TerraSeg 343bac53852b6c7f84f661ff3afade8ac0d32b43 "$M/TerraSeg/checkpoints" terraseg_s.pth

hub_clone() {   # hub_clone <dinov2|dinov3> <commit>: torch-hub code folder at a fixed commit
    local d="$H/facebookresearch_$1_main"
    [ -f "$d/.megra_setup_done" ] && return
    rm -rf "$d"; git init --quiet "$d"
    git -C "$d" fetch --quiet --depth 1 "https://github.com/facebookresearch/$1.git" "$2"
    git -C "$d" checkout --quiet FETCH_HEAD
    echo "$2" > "$d/.megra_setup_done"; echo "  $1 hub code @ ${2:0:7}"
}
echo "[4/6] torch-hub caches (DINOv2 for SAM 3D Objects / LDCM, DINOv3 for SAM 3D Body), used offline by the patches"
H="$TORCH_HOME/hub"
hub_clone dinov2 7764ea0f912e53c92e82eb78a2a1631e92725fc8
hub_clone dinov3 6876159a11b4df116f30f667f8c9888617df0751
for w in dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth; do
    f="$H/checkpoints/$(basename $w)"
    [ -s "$f" ] || { wget -q -O "$f.part" "https://dl.fbaipublicfiles.com/dinov2/$w" && mv "$f.part" "$f"; }
done

echo "[5/6] Hugging Face cache (MoGe, built by SAM 3D Objects' pipeline)"
MOGE_REV=ad326bfb61facd6c52b5a825bc1e34d7c97d9672
python -c "from huggingface_hub import snapshot_download; snapshot_download('Ruicheng/moge-vitl', revision='$MOGE_REV'); print('  Ruicheng/moge-vitl @ ${MOGE_REV:0:7} cached')"
# SAM 3D loads it as 'main' (offline at run time): point main at the pinned revision
mkdir -p "$HF_HOME/hub/models--Ruicheng--moge-vitl/refs"
printf '%s' "$MOGE_REV" > "$HF_HOME/hub/models--Ruicheng--moge-vitl/refs/main"

echo "[6/6] gated checkpoints (facebook/sam3, facebook/sam-3d-objects, facebook/sam-3d-body-dinov3: access and a
      Hugging Face login needed, see README section 5)"
[ -f "$M/sam3/sam3.pt" ] || hf_get facebook/sam3 3c879f39826c281e95690f02c7821c4de09afae7 "$M/sam3" sam3.pt
if [ ! -f "$M/sam-3d-objects/checkpoints/hf/pipeline.yaml" ]; then
    hf_get facebook/sam-3d-objects 2e73555018d2741ccd486e56c24fac41155a1dc6 "$M/sam-3d-objects/checkpoints/hf-download"
    mv "$M/sam-3d-objects/checkpoints/hf-download/checkpoints" "$M/sam-3d-objects/checkpoints/hf"
    rm -rf "$M/sam-3d-objects/checkpoints/hf-download"
fi
[ -f "$M/sam-3d-body/checkpoints/sam-3d-body-dinov3/model.ckpt" ] || \
    hf_get facebook/sam-3d-body-dinov3 11aaa346c7204874a1cbafe3d39a979080b2c55a "$M/sam-3d-body/checkpoints/sam-3d-body-dinov3"

echo "Done. Run the pipeline with  MEGRA_MODELS=$M  (and TORCH_HOME / HF_HOME as above, see README)."
