import numpy as np, pandas as pd
from scipy.stats import skew

NONE_COLS = ["PoolQC","MiscFeature","Alley","Fence","FireplaceQu","GarageType",
             "GarageFinish","GarageQual","GarageCond","BsmtQual","BsmtCond",
             "BsmtExposure","BsmtFinType1","BsmtFinType2","MasVnrType"]
ZERO_COLS = ["GarageYrBlt","GarageArea","GarageCars","BsmtFinSF1","BsmtFinSF2",
             "BsmtUnfSF","TotalBsmtSF","BsmtFullBath","BsmtHalfBath","MasVnrArea"]
QUAL = {"None":0,"Po":1,"Fa":2,"TA":3,"Gd":4,"Ex":5}
QUAL_COLS = ["ExterQual","ExterCond","BsmtQual","BsmtCond","HeatingQC",
             "KitchenQual","FireplaceQu","GarageQual","GarageCond","PoolQC"]

def _base(raw):
    df = raw.copy()
    df["MSSubClass"] = df["MSSubClass"].astype(str)
    df["MoSold"] = df["MoSold"].astype(str)
    df[NONE_COLS] = df[NONE_COLS].fillna("None")
    df[ZERO_COLS] = df[ZERO_COLS].fillna(0)
    return df

def _impute(df, s):
    df = df.copy()
    df["LotFrontage"] = (df["LotFrontage"]
                         .fillna(df["Neighborhood"].map(s["lot_by_nb"]))
                         .fillna(s["lot_med"]))
    for c, v in s["num_med"].items():
        if c in df: df[c] = df[c].fillna(v)
    for c, v in s["cat_mode"].items():
        if c in df: df[c] = df[c].fillna(v)
    return df

def _engineer(df):
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["TotalBath"] = (df["FullBath"] + 0.5*df["HalfBath"]
                       + df["BsmtFullBath"] + 0.5*df["BsmtHalfBath"])
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    for c in QUAL_COLS:
        df[c] = df[c].map(QUAL)
    df["BsmtExposure"] = df["BsmtExposure"].map({"None":0,"No":1,"Mn":2,"Av":3,"Gd":4})
    df["GarageFinish"] = df["GarageFinish"].map({"None":0,"Unf":1,"RFn":2,"Fin":3})
    return df

def fit_stats(train_raw):
    df = _base(train_raw)
    s = {"lot_by_nb": df.groupby("Neighborhood")["LotFrontage"].median().to_dict(),
         "lot_med": df["LotFrontage"].median()}
    num = df.select_dtypes(include=np.number).columns
    cat = df.select_dtypes(exclude=np.number).columns
    s["num_med"] = df[num].median().to_dict()
    s["cat_mode"] = df[cat].mode().iloc[0].to_dict()
    tmp = _engineer(_impute(df, s))
    n = tmp.select_dtypes(include=np.number).columns
    sk = tmp[n].apply(skew)
    s["skew_cols"] = list(sk[sk > 0.75].index)
    return s

def transform(raw, s, columns=None):
    df = _engineer(_impute(_base(raw), s))
    for c in s["skew_cols"]:
        df[c] = np.log1p(df[c].clip(lower=0))
    df = pd.get_dummies(df, dtype=float)
    if columns is not None:
        df = df.reindex(columns=columns, fill_value=0.0)
    return df
