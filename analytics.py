"""Local data analysis, read-only SQL and supervised ML."""
import io
import re
import sqlite3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, f1_score, confusion_matrix

def ingest(raw, filename):
    if len(raw)>10*1024*1024: raise ValueError("File must be under 10 MB.")
    if filename.lower().endswith(".xlsx"):
        df=pd.read_excel(io.BytesIO(raw))
    elif filename.lower().endswith(".csv"):
        try: df=pd.read_csv(io.BytesIO(raw))
        except UnicodeDecodeError: df=pd.read_csv(io.BytesIO(raw),encoding="latin-1")
    else: raise ValueError("Upload a CSV or XLSX file.")
    if df.empty: raise ValueError("Dataset is empty.")
    if len(df)>100000 or len(df.columns)>100: raise ValueError("Limit: 100,000 rows and 100 columns.")
    df.columns=[str(c).strip() for c in df.columns]
    if len(set(df.columns))!=len(df.columns) or any(not c for c in df.columns): raise ValueError("Column names must be unique and non-empty.")
    return df.replace([np.inf,-np.inf],np.nan)

def records(df):
    return __import__("json").loads(df.to_json(orient="records",date_format="iso"))

def clean(df):
    out=df.copy()
    for c in out.select_dtypes(include=["object","string"]):
        out[c]=out[c].map(lambda x: x.strip() if isinstance(x,str) else x).replace("",np.nan)
    out=out.drop_duplicates()
    # Preserve missing values for honest profiling; ML imputes training features only.
    return out.reset_index(drop=True)

def profile(df):
    num=list(df.select_dtypes(include="number").columns)
    cols=[]
    for c in df:
        s=df[c]; numeric=c in num
        cols.append({"name":c,"type":str(s.dtype),"missing":int(s.isna().sum()),"unique":int(s.nunique()),
                     "mean":round(float(s.mean()),2) if numeric and s.notna().any() else None})
    return {"rows":len(df),"columns":len(df.columns),"missing":int(df.isna().sum().sum()),
            "duplicates":int(df.duplicated().sum()),"fields":cols,"numeric":num,
            "preview":records(df.head(15))}

def aggregate(df, group, metric, method):
    if group not in df: raise ValueError("Select a valid group column.")
    if method=="count":
        result=df.groupby(group,dropna=False).size().rename("value")
    else:
        if metric not in df.select_dtypes(include="number"): raise ValueError("Select a numeric metric.")
        g=df.groupby(group,dropna=False)[metric]
        if method=="sum": result=g.sum(min_count=1)
        elif method=="mean": result=g.mean()
        else: raise ValueError("Invalid aggregation.")
    result=result.dropna().sort_values(ascending=False).head(12)
    return [{"label":"(Missing)" if pd.isna(k) else str(k),"value":float(v)} for k,v in result.items()]

def sql_query(df,query):
    if len(query)>5000 or not re.match(r"^\s*(select|with)\b",query,re.I): raise ValueError("Only SELECT or WITH queries are allowed.")
    with sqlite3.connect(":memory:") as conn:
        df.to_sql("data",conn,index=False)
        allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION,sqlite3.SQLITE_RECURSIVE}
        conn.set_authorizer(lambda action,*args: sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY)
        steps=[0]
        def progress():
            steps[0]+=1
            return int(steps[0]>1500)
        conn.set_progress_handler(progress,1000)
        cur=conn.execute(query)
        names=[d[0] for d in cur.description]
        rows=cur.fetchmany(201)
        return {"columns":names,"rows":[[v if not isinstance(v,float) or np.isfinite(v) else None for v in r] for r in rows[:200]],"truncated":len(rows)>200}

def ask(df,question):
    q=question.lower().strip()
    p=profile(df)
    if any(w in q for w in ["missing","null","blank"]):
        items=[f'{c["name"]}: {c["missing"]}' for c in p["fields"] if c["missing"]]
        return {"answer":f'{p["missing"]} missing cells. '+(", ".join(items) if items else "No missing values."),"chart":[]}
    if "duplicate" in q: return {"answer":f'{p["duplicates"]} duplicate rows. Use Clean Data to remove them.',"chart":[]}
    if any(w in q for w in ["summary","overview","shape","rows","columns","dataset"]):
        return {"answer":f'{p["rows"]:,} rows, {p["columns"]} columns, {p["missing"]} missing cells and {p["duplicates"]} duplicate rows.',"chart":[]}
    # Match whole column names, treating underscores as spaces.
    normalized=re.sub(r"[^a-z0-9]+"," ",q)
    def mentioned(c):
        return re.search(r"\b"+re.escape(re.sub(r"[^a-z0-9]+"," ",c.lower()).strip())+r"\b",normalized) is not None
    nums=[c for c in p["numeric"] if mentioned(c)]
    groups=[c for c in df if c not in p["numeric"] and mentioned(c)]
    method="mean" if any(w in q for w in ["average","mean"]) else "count" if "count" in q else "sum"
    metric=nums[0] if nums else None
    if groups and (metric or method=="count"):
        data=aggregate(df,groups[0],metric,method)
        if not data: return {"answer":"No non-missing results for this query.","chart":[]}
        first=data[0]
        return {"answer":f'{method.title()} of {metric or "rows"} by {groups[0]}. Highest: {first["label"]} ({first["value"]:,.2f}). Showing up to 12 groups.',"chart":data}
    if metric:
        s=df[metric].dropna()
        if s.empty: return {"answer":"This column has no numeric values.","chart":[]}
        if "highest" in q or "maximum" in q or "max " in q: val=s.max(); op="Maximum"
        elif "lowest" in q or "minimum" in q or "min " in q: val=s.min(); op="Minimum"
        elif method=="mean": val=s.mean(); op="Average"
        elif method=="count": val=s.count(); op="Non-missing count"
        else: val=s.sum(); op="Total"
        return {"answer":f'{op} of {metric}: {val:,.2f}.',"chart":[]}
    return {"answer":"I support dataset summaries, missing values, duplicates, totals, averages, and grouped analysis. Use exact column names, e.g. 'total Revenue by Region'. This local assistant uses rules, not an external LLM.","chart":[]}

def train(df,target,features,task):
    if target not in df or not features or target in features or any(c not in df for c in features): raise ValueError("Choose a target and at least one different feature.")
    if len(set(features))!=len(features): raise ValueError("Duplicate features.")
    data=df[features+[target]].dropna(subset=[target]).drop_duplicates()
    if len(data)<30: raise ValueError("At least 30 distinct labelled rows are required.")
    X=data[features].copy(); y=data[target]
    numeric=list(X.select_dtypes(include="number").columns)
    cat=[c for c in features if c not in numeric]
    for c in cat:
        if X[c].nunique()>100: raise ValueError(f"'{c}' has too many categories. Exclude IDs, dates or free text.")
        X[c]=X[c].map(lambda v: str(v) if pd.notna(v) else np.nan)
    if task=="regression":
        y=pd.to_numeric(y,errors="coerce")
        if y.isna().any() or y.nunique()<2: raise ValueError("Regression needs a varying numeric target.")
        models={"Linear regression":LinearRegression(),"Random forest":RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=1)}
        strat=None
    elif task=="classification":
        y=y.astype(str)
        if not 2<=y.nunique()<=15 or y.value_counts().min()<5: raise ValueError("Classification needs 2–15 classes, each with at least 5 rows.")
        models={"Logistic regression":LogisticRegression(max_iter=1000),"Random forest":RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=1)}
        strat=y
    else: raise ValueError("Invalid task.")
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=max(.2,(y.nunique()/len(y) if strat is not None else 0)),random_state=42,stratify=strat)
    results=[]
    for name,model in models.items():
        pre=ColumnTransformer([("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),numeric),
          ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cat)])
        pipe=Pipeline([("preprocessing",pre),("model",model)])
        pipe.fit(Xtr,ytr); pred=pipe.predict(Xte)
        if task=="regression":
            metrics={"MAE":round(float(mean_absolute_error(yte,pred)),3),"R²":round(float(r2_score(yte,pred)),3)}
        else:
            metrics={"Accuracy":round(float(accuracy_score(yte,pred)),3),"Macro F1":round(float(f1_score(yte,pred,average="macro",zero_division=0)),3)}
        results.append({"model":name,"metrics":metrics,"examples":[{"actual":str(a),"predicted":str(round(float(b),2)) if task=="regression" else str(b)} for a,b in zip(yte.iloc[:10],pred[:10])]})
    return {"task":task,"train_rows":len(Xtr),"test_rows":len(Xte),"results":results,"note":"Fixed random split; preprocessing fit only on training data. Exclude identifiers and features unavailable at prediction time. For time-series use chronological validation instead."}
