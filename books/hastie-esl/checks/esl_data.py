#!/usr/bin/env python3
"""The book's own datasets, from the R package ElemStatLearn (version 2015.6.26.2).

The package is archived on CRAN. Its data files are read from the read-only GitHub
mirror of CRAN (github.com/cran/ElemStatLearn), cached under .scratch/esl-data/ at the
repository root (git-ignored), and checked against the SHA-256 digests below, so a
changed file is refused rather than silently used.

    from esl_data import load
    prostate = load("prostate")          # pandas DataFrame, as in R
    mix = load("mixture.example")        # dict of numpy arrays (an R list)

Needs: pip install rdata pandas   (pure Python, no R).

    python3 books/hastie-esl/checks/esl_data.py      # fetch everything and print shapes

Datasets the book uses that are not in the package come from the next most official public
copy, fetched, cached and pinned the same way (EXTRA below); `load` returns them too:

    sachs        protein flow cytometry, 7,466 cells x 11 proteins (Sachs et al. 2005), book website
    khan         SRBCT microarray, 2,308 genes, 63 train / 25 test (20 labelled), book website
    14cancer     Ramaswamy 14-cancer microarray, 16,063 genes, 144 train / 54 test, and the book's
                 8 CV folds of Section 18.3 (cvfolds.txt), book website
    radsens      radiation sensitivity microarray, 12,625 genes x 58 patients, book website
    staudt       Rosenwald DLBCL survival, 7,399 genes x 240 patients and the 160-patient training
                 indices of Bair et al., from Tibshirani's superpc page
    leukemia     Golub et al. 1999, 72 samples x 7,129 genes (first 38 are the original training
                 set), OpenML data set 1104
    cal_housing  California housing (Pace and Barry 1997), 20,640 block groups, StatLib's cadata.txt
    satimage     STATLOG Landsat 3x3 neighbourhoods, 4,435 train / 2,000 test, UCI repository
    frey         Brendan Frey's 1,965 face images, 28 x 20, Sam Roweis's data page as kept by the
                 Internet Archive (the live page refuses automated requests)
    cgh          the CGH example data of Tibshirani and Wang's cghFLasso package (CRAN archive)
    mnist        through ../../murphy-pml-intro/checks/pml_data.py

Not found anywhere public, so pages keep disclosed stand-ins: the New Zealand trawl data
(Sec. 10.14.2), the EEG recording of Fig. 14.41, the prostate SELDI-TOF spectra (Fig. 18.7), the
Leslie et al. protein corpus and the 48 abstracts (Sec. 18.5). The CBCL faces (Fig. 14.33) are
public but licensed for internal research use only, so that figure runs on the ZIP threes.
"""
from __future__ import annotations

import hashlib
import io
import re
import sys
import urllib.request
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / ".scratch" / "esl-data"
URL = "https://raw.githubusercontent.com/cran/ElemStatLearn/master/data/{name}.RData"
ESL_SITE = "https://hastie.su.domains/ElemStatLearn/datasets/"
SUPERPC = "https://tibshirani.su.domains/superpc/"

EXTRA = {  # cache name: (url, sha256)
    "sachs.data": (ESL_SITE + "sachs.data", "0c84361e9b32211b4b52e997cfbef27592437a4cf172c71d938021fcb659f4c1"),
    "khan.xtrain": (ESL_SITE + "khan.xtrain", "d26ca714cadc431334445da03fa7b439532b96fd733a69875c8f4d8164a7e9ed"),
    "khan.ytrain": (ESL_SITE + "khan.ytrain", "4433c5fda758419eaa17ef0417394fcf21f2d8eb745d5b9b9f0148a2760a570b"),
    "khan.xtest": (ESL_SITE + "khan.xtest", "a667a863ea75d96e6ded2adb3a759f4b25d6e1d3d38f5eb397c2def031fc6702"),
    "khan.ytest": (ESL_SITE + "khan.ytest", "f17ad3db2e5bbdcd6a12f300df72e8b9d7633066b17e58cd1d06951f3bf96ba7"),
    "14cancer.xtrain": (ESL_SITE + "14cancer.xtrain", "fb83e5180e70e7807b994e9b621cca39113c5b7447f1c7ea39c6b9feb2df3c28"),
    "14cancer.ytrain": (ESL_SITE + "14cancer.ytrain", "98710762400c17ab2f7928e599708f99d20babb3ff9d16888c2653050a8cf6a7"),
    "14cancer.xtest": (ESL_SITE + "14cancer.xtest", "135fa53fb5006b58fa040319754731a7c2a08f99fe2126bff3dbb8cefb7bc1ef"),
    "14cancer.ytest": (ESL_SITE + "14cancer.ytest", "4bc40d4ddc934436824821e2d0bd9609a8402f5199c52e463ce540f49259c335"),
    "cvfolds.txt": (ESL_SITE + "cvfolds.txt", "6efca21de2648b80b5df1eee060b555e9fb57116b452a4236979aabf0c4f4af6"),
    "radsens.x": (ESL_SITE + "radsens.x", "f9f5be005fdc9fab03a931d30b2362ba3fbfe6ec870536f53e82a2c72ce8711d"),
    "radsens.y": (ESL_SITE + "radsens.y", "9aa00599219b8b836e32c72d5e8d985434b28990a33762d34a67f7fd5e66020b"),
    "staudt.x": (SUPERPC + "staudt.x", "fafb6098147ffabdeeae87dbbc38e0c86bd44f1edb543bed9c94464e69ed3d32"),
    "staudt.tim": (SUPERPC + "staudt.tim", "6dfb467d61c2353d97025e8197959cad4aff347e9ad10c9775bc06dbac325d52"),
    "staudt.status": (SUPERPC + "staudt.status", "17f27f38a3362e82487c098ea17dddcae0d2cc1bf2906d04ba59c1a846b1790b"),
    "staudt.train.indices": (SUPERPC + "staudt.train.indices", "4c60db05822fbb0745e11bb9662ea0ce51dc8b7749686db3df5997cad3e5c0a3"),
    "leukemia.arff": ("https://openml.org/data/v1/download/53987/leukemia.arff", "b10d7bfd33b8b881cbf3a1a30ea3d8ebeb0fa39d741f35b6d82d59daa5fa5ed7"),
    "houses.zip": ("https://lib.stat.cmu.edu/datasets/houses.zip", "8b18f0a01cf9c99a65174d18fa582aa31971dfe55a26ad794f3299937c3708d7"),
    "statlog-landsat.zip": ("https://archive.ics.uci.edu/static/public/146/statlog+landsat+satellite.zip", "7c54e0e11c872a1b0b647da370d596dcb06746159cce4121d92ccd70b7d7ce3c"),
    "frey_rawface.mat": ("https://web.archive.org/web/20110426061715id_/http://www.cs.nyu.edu/~roweis/data/frey_rawface.mat", "265a83a23adb081755cd3de375509828e690324d1d60f076b8ecebc840d59c64"),
    "cghFLasso_0.2-1.tar.gz": ("https://cran.r-project.org/src/contrib/Archive/cghFLasso/cghFLasso_0.2-1.tar.gz", "6e697959b35a3ceb2baa1542ef81f0335006a5a9c937f0173c6483979cb4302c"),
}
SACHS_PROTEINS = ["praf", "pmek", "plcg", "PIP2", "PIP3", "p44/42", "pakts473", "PKA", "PKC", "P38", "pjnk"]
KHAN_CLASSES = ["BL", "EWS", "NB", "RMS"]  # labels 1..4 in khan.y*: the class counts (8, 23, 12, 20 train) fix this order; the info file lists the names in another order
CANCER14_CLASSES = ["breast", "prostate", "lung", "colorectal", "lymphoma", "bladder", "melanoma",
                    "uterus", "leukemia", "renal", "pancreas", "ovary", "meso", "cns"]


def fetch(url: str, sha: str, p: Path) -> Path:
    """Download `url` to `p` once, then refuse it unless its SHA-256 is `sha`."""
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "textbook-companion-data-fetch"})
        with urllib.request.urlopen(req, timeout=600) as r:
            tmp.write_bytes(r.read())
        tmp.replace(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != sha:
        raise ValueError(f"{p}: SHA-256 {digest} does not match the pinned {sha}")
    return p


def extra_path(name: str) -> Path:
    url, sha = EXTRA[name]
    return fetch(url, sha, CACHE / name)


def read_arff(p: Path):
    """A dense ARFF file as a pandas DataFrame (numeric, nominal and string columns)."""
    import pandas as pd
    names = []
    head, body = re.split(r"(?im)^@data\s*$", p.read_text(errors="replace"), maxsplit=1)
    for line in head.splitlines():
        m = re.match(r"(?i)@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)", line.strip())
        if m:
            names.append(m.group(1).strip("'\""))
    df = pd.read_csv(io.StringIO(body), header=None, names=names, quotechar="'", skipinitialspace=True,
                     comment="%", na_values=["?"])
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    return df


def _ws(p: Path):
    import numpy as np
    return np.array(p.read_text().split(), dtype=float)


def _matrix(name: str, ncol: int):
    """A whitespace text matrix stored one row per line (genes x samples)."""
    v = _ws(extra_path(name))
    return v.reshape(-1, ncol)


def load_extra(name: str):
    import numpy as np
    if name == "sachs":
        # DataFrame (7466 cells, 11 proteins), raw fluorescence values as the book's website holds them
        import pandas as pd
        return pd.DataFrame(_ws(extra_path("sachs.data")).reshape(-1, 11), columns=SACHS_PROTEINS)
    if name == "khan":
        # dict: xtrain (63, 2308), ytrain (63,) in 1..4 (BL, EWS, NB, RMS), xtest (25, 2308), ytest (25,) with 0 for the
        # five test samples that are not SRBCT (NA in the file); classes KHAN_CLASSES
        yte = np.array([0 if t == "NA" else int(t) for t in extra_path("khan.ytest").read_text().split()])
        ytr = _ws(extra_path("khan.ytrain")).astype(int)
        return {"xtrain": _matrix("khan.xtrain", len(ytr)).T, "ytrain": ytr,
                "xtest": _matrix("khan.xtest", len(yte)).T, "ytest": yte, "classes": np.array(KHAN_CLASSES)}
    if name == "14cancer":
        # dict: xtrain (144, 16063), ytrain (144,) in 1..14, xtest (54, 16063), ytest (54,), and
        # cvfolds: the 8 folds of Sec. 18.3 from the book's cvfolds.txt, as 0-based training-row indices
        # (the file has a header X1..X8 and one row per block of 8 patients, one patient per fold)
        ytr = _ws(extra_path("14cancer.ytrain")).astype(int)
        yte = _ws(extra_path("14cancer.ytest")).astype(int)
        rows = [ln.split()[1:] for ln in extra_path("cvfolds.txt").read_text().splitlines()[1:] if ln.strip()]
        cv = np.array(rows, dtype=int) - 1
        assert sorted(cv.ravel().tolist()) == list(range(len(ytr))), "cvfolds.txt is not a partition of the training set"
        return {"xtrain": _matrix("14cancer.xtrain", len(ytr)).T, "ytrain": ytr,
                "xtest": _matrix("14cancer.xtest", len(yte)).T, "ytest": yte,
                "classes": np.array(CANCER14_CLASSES), "cvfolds": [np.sort(cv[:, j]) for j in range(cv.shape[1])]}
    if name == "radsens":
        # dict: x (58 patients, 12625 genes), y (58,) 1 = not sensitive, 2 = radiation sensitive
        y = _ws(extra_path("radsens.y")).astype(int)
        return {"x": _matrix("radsens.x", len(y)).T, "y": y}
    if name == "staudt":
        # dict: x (240 patients, 7399 genes), time (240,) years, status (240,) 1 = death observed,
        # train (160,) 0-based indices of Bair et al.'s training patients
        t = _ws(extra_path("staudt.tim"))
        return {"x": _matrix("staudt.x", len(t)).T, "time": t, "status": _ws(extra_path("staudt.status")).astype(int),
                "train": _ws(extra_path("staudt.train.indices")).astype(int) - 1}
    if name == "leukemia":
        # dict: x (72, 7129), y (72,) 0 = ALL, 1 = AML, genes (7129,); rows 0..37 are Golub's training set
        df = read_arff(extra_path("leukemia.arff"))
        return {"x": df.drop(columns="CLASS").to_numpy(float), "y": (df["CLASS"] == "AML").to_numpy(int),
                "genes": np.array(df.columns[:-1])}
    if name == "cal_housing":
        # DataFrame (20640, 9): MedHouseVal, MedInc, HouseAge, TotRooms, TotBedrooms, Population,
        # Households, Latitude, Longitude, exactly as cadata.txt lists them
        import pandas as pd, zipfile
        with zipfile.ZipFile(extra_path("houses.zip")) as z:
            raw = z.read("cadata.txt").decode("latin1")
        nums = [ln for ln in raw.splitlines() if re.match(r"^\s*[-0-9.]+e[+-]\d+", ln)]
        v = np.array(" ".join(nums).split(), dtype=float).reshape(-1, 9)
        return pd.DataFrame(v, columns=["MedHouseVal", "MedInc", "HouseAge", "TotRooms", "TotBedrooms",
                                        "Population", "Households", "Latitude", "Longitude"])
    if name == "satimage":
        # dict: xtrain (4435, 36), ytrain (4435,), xtest (2000, 36), ytest (2000,); classes 1,2,3,4,5,7.
        # Columns run over the 3x3 neighbourhood row by row, 4 spectral bands per pixel; the centre
        # pixel's bands are columns 16..19.
        import zipfile
        with zipfile.ZipFile(extra_path("statlog-landsat.zip")) as z:
            tr = np.loadtxt(io.BytesIO(z.read("sat.trn")))
            te = np.loadtxt(io.BytesIO(z.read("sat.tst")))
        return {"xtrain": tr[:, :36], "ytrain": tr[:, 36].astype(int), "xtest": te[:, :36], "ytest": te[:, 36].astype(int)}
    if name == "frey":
        # (1965, 28, 20) uint8 face images
        from scipy.io import loadmat
        return loadmat(extra_path("frey_rawface.mat"))["ff"].T.reshape(-1, 28, 20)
    if name == "cgh":
        # dict: GBM.y (990,) the glioblastoma profile of Tibshirani and Wang (ESL Fig. 18.8), plus
        # NormalArray, DiseaseArray (2270, 3), chromosome, nucposition
        import rdata, tarfile
        with tarfile.open(extra_path("cghFLasso_0.2-1.tar.gz")) as t:
            raw = t.extractfile("cghFLasso/data/CGH.rda").read()
        p = CACHE / "CGH.rda"
        p.write_bytes(raw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = rdata.conversion.convert(rdata.parser.parse_file(p))["CGH"]
        return {str(k): np.asarray(v) for k, v in obj.items()}
    if name == "mnist":
        sys.path.insert(0, str(ROOT / "books" / "murphy-pml-intro" / "checks"))
        from pml_data import load as pml_load
        return pml_load("mnist")
    raise KeyError(name)


EXTRA_NAMES = ["sachs", "khan", "14cancer", "radsens", "staudt", "leukemia", "cal_housing", "satimage",
               "frey", "cgh", "mnist"]

SHA256 = {
    "SAheart": "5fdc08ced9980b80290ad15ef1d0694e0b7f3df702238b3cb4ae05de3af168fe",
    "bone": "23181b1d1814dc7c4019e286c517b64da56edc5da978953656bc09e3773b2f6a",
    "countries": "15bdb2c860d8427b40a58989bda276bacb276635889553e3ec47a9877b70a2fb",
    "galaxy": "a1e9300745100ebff02d824ad092e0d198153e739d9c0fcdb35fdb51db24c619",
    "marketing": "eb0a84d23b32377d783f1fa723d08fa67dcee54af70e92f3b6fdca5c5f4dbfef",
    "mixture.example": "eb4bc73d0d7668959a3db2f487d72f064ac2fe4f037908ac32853624cb821c8d",
    "nci": "9250e8113259ea632e9be3330ea7adff0f287368bff630272f0cdc8acab42b27",
    "orange10.test": "86035bddae56f80783d3f7815f7eb6703a3bee2bcc067f2904b6ad68f17e2ded",
    "orange10.train": "00eadd58ef5e468a9225434b995cb702b619a623706bbbba6b55a45c5d387261",
    "orange4.test": "9fa6bc5ea71fe62a0094b5b6689ca46a5b1a2712ed5d7113d498806ba637bef7",
    "orange4.train": "d7c097d93232f5669272acaab8e2a2f7163a5ec9f6523faa4381bd72d5d4f695",
    "ozone": "4b869105c30da6f64cd6617929d24181559af41be9ec815eea9fcebc5d73fcc0",
    "phoneme": "4dea961c4450d436210417f01c8d12fa94e3ab4506bdd5680e0e976e1be4285c",
    "prostate": "152ce4df9f6d4598da8952550c05a1b925d54285d043029eb46eea24c4a0ff41",
    "spam": "6bdc225d7cf499a9dbf93191fcb33d6a7c112cdc2c6a589092a90f4abec2bc07",
    "vowel.test": "c408ec2d6601ff5824aee7f4bb91c9d5fbfd1312c9563a563d76d7bc85031828",
    "vowel.train": "475f2f4aa9850f07a79c14cb05b065a3a9d10c691e1c638cba0e95ae7448df1a",
    "waveform.test": "781c594d016d9126dbcc48d235aa42cee7dee80afcb733c1af939e621d58f924",
    "waveform.train": "fc2eb0a46f9ab866559818a6a8b6015eaa1d6335bbcadba250e9a98aeb427974",
    "zip.test": "dd652f33aa679d1a71662a0df49b75dac30b616dac1a51c353fd21109301782a",
    "zip.train": "68cc11b888f8f199b91500818358855ef352dc7f7cb0f599f4a3323fae4eef8b",
}


def path(name: str) -> Path:
    """Local path of one .RData file, fetched and verified on first use."""
    if name not in SHA256:
        raise KeyError(f"{name!r} is not an ElemStatLearn dataset; known: {sorted(SHA256)}")
    p = CACHE / f"{name}.RData"
    if not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(URL.format(name=name), timeout=60) as r:
            tmp.write_bytes(r.read())
        tmp.replace(p)
    digest = hashlib.sha256(p.read_bytes()).hexdigest()
    if digest != SHA256[name]:
        raise ValueError(f"{p}: SHA-256 {digest} does not match the pinned {SHA256[name]}")
    return p


def load(name: str):
    """The R object named `name`: a pandas DataFrame, or a dict for an R list.

    Names in EXTRA_NAMES are the datasets outside the package; see the module docstring."""
    if name in EXTRA_NAMES:
        return load_extra(name)
    import rdata  # pip install rdata pandas

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # rdata warns that R's "matrix" class has no converter
        obj = rdata.conversion.convert(rdata.parser.parse_file(path(name)))[name]
    if isinstance(obj, dict):
        import numpy as np
        return {str(k): np.asarray(v) for k, v in obj.items()}
    return obj


if __name__ == "__main__":
    for n in sorted(SHA256) + EXTRA_NAMES:
        o = load(n)
        if isinstance(o, tuple):
            print(f"{n:16s} {[tuple(a.shape for a in part) for part in o]}")
            continue
        shape = {k: v.shape for k, v in o.items()} if isinstance(o, dict) else o.shape
        print(f"{n:16s} {shape}")
