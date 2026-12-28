# %% Pull the raw CRSP monthly files from WRDS into raw/
# Needs a WRDS account; the connection asks for your username and password.
import os

import wrds

raw_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
os.makedirs(raw_dir, exist_ok=True)
db = wrds.Connection()

# %% Legacy monthly stock file
msf = db.raw_sql("select permno, permco, date, ret, retx, prc, shrout from crsp.msf", date_cols=["date"])
msf.reset_index(drop=True).to_csv(os.path.join(raw_dir, "msf.csv.gz"), index=False)

# %% Name history (share and exchange codes over time) and delistings
names = db.raw_sql("select permno, namedt, nameendt, shrcd, exchcd, siccd, ticker, comnam from crsp.msenames",
                   date_cols=["namedt", "nameendt"])
names.to_csv(os.path.join(raw_dir, "msenames.csv.gz"), index=False)
delistings = db.raw_sql("select permno, dlstdt, dlret, dlretx, dlstcd from crsp.msedelist", date_cols=["dlstdt"])
delistings.to_csv(os.path.join(raw_dir, "msedelist.csv.gz"), index=False)

# %% CIZ (v2) monthly file from 2024 on, for the months after the legacy file ends
v2_available = db.raw_sql("""select column_name from information_schema.columns
                             where table_schema = 'crsp' and table_name = 'msf_v2'""")["column_name"].tolist()
v2_wanted = ["permno", "permco", "mthcaldt", "mthret", "mthretx", "mthprc", "shrout", "sharetype", "securitytype",
             "securitysubtype", "usincflg", "issuertype", "primaryexch", "conditionaltype", "tradingstatusflg",
             "mthdelflg", "mthprcflg"]
v2_columns = [column for column in v2_wanted if column in v2_available]
msf_v2 = db.raw_sql(f"select {', '.join(v2_columns)} from crsp.msf_v2 where mthcaldt >= '2024-01-01'",
                    date_cols=["mthcaldt"])
msf_v2.reset_index(drop=True).to_csv(os.path.join(raw_dir, "msf_v2_2024on.csv.gz"), index=False)
db.close()
