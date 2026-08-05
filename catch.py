import pandas as pd
import os


def sp(name):
    # input_file = f"C:/Users/User/Desktop/ls/excel322/補植後2/{name}/{name}send_key.xlsx"
    input_file = f"A1 香蕉send_key6.xlsx"

    out_dir_early = f"may2/A1 香蕉/A1 香蕉front_5.xlsx"
    val_dir_early = f"may2/A1 香蕉/A1 香蕉val_5.xlsx"
    out_dir_sep   = f"may2/A1 香蕉/A1 香蕉backend_5.xlsx"
    # out_dir_early = f"C:/Users/User/Desktop/ls/scencie/many_year/all/{name}/{name}front.xlsx"
    # val_dir_early = f"C:/Users/User/Desktop/ls/scencie/many_year/all/{name}/{name}val.xlsx"
    # out_dir_sep   = f"C:/Users/User/Desktop/ls/scencie/many_year/all/{name}/{name}backend.xlsx"

    df = pd.read_excel(input_file)

    def roc_to_ad(date_str):
        y, m, d = date_str.split('/')
        return f"{int(y) + 1911}-{m}-{d}"

    df['日期'] = df['日期'].astype(str).apply(roc_to_ad)
    df['日期'] = pd.to_datetime(df['日期'])

    df_early = df[(df['日期'] >= "2009-01-01") & (df['日期'] <= "2026-04-22")].copy()
    df_val   = df[(df['日期'] >= "2026-04-23") & (df['日期'] <= "2026-04-30")].copy()
    df_sep   = df[(df['日期'] >= "2026-05-01") & (df['日期'] <= "2026-06-01")].copy()
    # df_early = df[(df['日期'] >= "2016-05-01") & (df['日期'] <= "2026-03-24")].copy()
    # df_val   = df[(df['日期'] >= "2026-03-25") & (df['日期'] <= "2026-04-30")].copy()
    # df_sep   = df[(df['日期'] >= "2026-05-01") & (df['日期'] <= "2026-06-01")].copy()

    def ad_to_roc(dt):
        return f"{dt.year - 1911}/{dt.month:02d}/{dt.day:02d}"

    df_early['日期'] = df_early['日期'].apply(ad_to_roc)
    df_val['日期']   = df_val['日期'].apply(ad_to_roc)
    df_sep['日期']   = df_sep['日期'].apply(ad_to_roc)

    df_early.to_excel(out_dir_early, index=False)
    df_val.to_excel(val_dir_early, index=False)
    df_sep.to_excel(out_dir_sep, index=False)

    print(f"{name}:  切割完成")
item = 0
# print(os.listdir("C:/Users/User/Desktop/ls/excel322/補植後2"))
# for i in os.listdir("C:/Users/User/Desktop/ls/excel322/補植後2"):
#     if item == 5:
#         pass
#     sp(i)
#     item += 1
sp('A1 香蕉')