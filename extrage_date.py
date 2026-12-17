from pathlib import Path
import eurostat
import pandas as pd

# Folderele proiectului
ROOT = Path(__file__).resolve().parent
DATA_IN = ROOT / "data_in"
DATA_IN.mkdir(exist_ok=True)

# Cele 27 de state membre UE (in codificarea oficiala Eurostat, Grecia este EL)
TARI_UE = {
    "AT": "Austria", "BE": "Belgia", "BG": "Bulgaria", "CY": "Cipru",
    "CZ": "Cehia", "DE": "Germania", "DK": "Danemarca", "EE": "Estonia",
    "EL": "Grecia", "ES": "Spania", "FI": "Finlanda", "FR": "Franta",
    "HR": "Croatia", "HU": "Ungaria", "IE": "Irlanda", "IT": "Italia",
    "LT": "Lituania", "LU": "Luxemburg", "LV": "Letonia", "MT": "Malta",
    "NL": "Tarile_de_Jos", "PL": "Polonia", "PT": "Portugalia", "RO": "Romania",
    "SE": "Suedia", "SI": "Slovenia", "SK": "Slovacia"
}

# Configurarea celor 8 indicatori Eurostat (cod tabel, nume coloana, filtre)
INDICATORI = [
    {
        "cod": "sdg_07_40",
        "nume": "Energie_Regenerabila_pct",
        "filtre": {"nrg_bal": ["REN"], "unit": ["PC"]}
    },
    {
        "cod": "sdg_07_30",
        "nume": "Productivitate_Energetica",
        "filtre": {"unit": ["EUR_KGOE", "PPS_KGOE"]}
    },
    {
        "cod": "sdg_07_50",
        "nume": "Dependenta_Import_Energie_pct",
        "filtre": {"siec": ["TOTAL"], "unit": ["PC"]}
    },
    {
        "cod": "sdg_07_11",
        "nume": "Consum_Energie_Gospodarii_Loc",
        "filtre": {"unit": ["KGOE"]}
    },
    {
        "cod": "sdg_07_60",
        "nume": "Saracie_Energetica_pct",
        "filtre": {"hhtyp": ["TOTAL"], "incgrp": ["TOTAL"], "unit": ["PC"]}
    },
    {
        "cod": "sdg_13_10",
        "nume": "Emisii_GES_Loc",
        "filtre": {"src_crf": ["TOTXMEMONIA", "TOTX4_MEMONIA", "TOTXMEMO"], "unit": ["T_HAB"]}
    },
    {
        "cod": "sdg_11_60",
        "nume": "Rata_Reciclare_Deseuri_pct",
        "filtre": {"unit": ["PC"]}
    },
    {
        "cod": "sdg_08_10",
        "nume": "PIB_Real_Loc",
        "filtre": {"na_item": ["B1GQ"], "unit": ["CLV10_EUR_HAB", "CLV20_EUR_HAB", "CLV15_EUR_HAB"]}
    }
]


def descarca_indicator(cfg_ind):
    cod = cfg_ind["cod"]
    print(f"Descarc {cod} ({cfg_ind['nume']})...")
    df = eurostat.get_data_df(cod)
    df.columns = [str(c) for c in df.columns]

    # Aplicam filtrele specificate (alegand prima varianta disponibila din lista)
    for col, optiuni in cfg_ind["filtre"].items():
        if col in df.columns:
            ales = next((v for v in optiuni if v in df[col].values), None)
            if ales is not None:
                df = df[df[col] == ales]

    geo_col = [c for c in df.columns if c.startswith("geo")][0]
    df = df[df[geo_col].isin(TARI_UE.keys())].copy()
    df = df.rename(columns={geo_col: "Cod_Tara"})

    # Daca raman mai multe randuri pe tara din cauza altor dimensiuni, pastram primul rand nenul
    df = df.drop_duplicates(subset=["Cod_Tara"], keep="first")
    return df.set_index("Cod_Tara")


def construieste_tabel_pentru_an(tabele_brute, an):
    an_str = str(an)
    rezultat = pd.DataFrame({
        "Cod_Tara": list(TARI_UE.keys()),
        "Tara": list(TARI_UE.values())
    }).set_index("Cod_Tara")

    for cfg_ind in INDICATORI:
        nume = cfg_ind["nume"]
        df_ind = tabele_brute[nume]
        if an_str in df_ind.columns:
            rezultat[nume] = pd.to_numeric(df_ind[an_str], errors="coerce")
        else:
            rezultat[nume] = pd.NA

    return rezultat.reset_index()


def main():
    tabele_brute = {}
    for cfg_ind in INDICATORI:
        tabele_brute[cfg_ind["nume"]] = descarca_indicator(cfg_ind)

    # Testam anii 2024, 2023 si 2022 pentru a alege anul cu cele mai putine valori lipsa
    ani_candidati = [2024, 2023, 2022]
    cel_mai_bun_an = None
    min_lipsuri = float("inf")
    tabele_pe_ani = {}

    print("\n--- Verificare acoperire date pe ani (27 tari x 8 indicatori = 216 valori) ---")
    for an in ani_candidati:
        df_an = construieste_tabel_pentru_an(tabele_brute, an)
        lipsuri = int(df_an.iloc[:, 2:].isna().sum().sum())
        tabele_pe_ani[an] = df_an
        print(f"Anul {an}: {lipsuri} valori lipsa")
        if lipsuri < min_lipsuri:
            min_lipsuri = lipsuri
            cel_mai_bun_an = an

    df_final = tabele_pe_ani[cel_mai_bun_an]
    cale_csv = DATA_IN / f"date_ue_energie_esg_{cel_mai_bun_an}.csv"
    df_final.to_csv(cale_csv, index=False)

    print(f"\nAm selectat automat anul {cel_mai_bun_an} ({min_lipsuri} valori lipsa).")
    print(f"Fisier salvat in: {cale_csv}")
    print("\nValori lipsa pe coloane:")
    print(df_final.isna().sum())
    print("\nPrimele 5 randuri:")
    print(df_final.head())


if __name__ == "__main__":
    main()