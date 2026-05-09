import pandas as pd

def load_data(file_path):
    df = pd.read_csv(file_path, sep=';')
    df["Label"] = df["Label"].str.strip().str.replace('"', '', regex=False)
    return df

def load_messages_by_id(path):
    df = pd.read_csv(path, sep=";")
    return df