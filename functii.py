import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA
import urllib.request
import geopandas as gpd
from shapely.geometry import box
URL_HARTA_GISCO = [
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_20M_2024_4326.geojson",
    "https://gisco-services.ec.europa.eu/distribution/v2/countries/geojson/CNTR_RG_20M_2020_4326.geojson"
]


def incarca_si_pregateste_date(cale_csv):
    # Citim fisierul csv si separam coloanele de identificare (Cod_Tara, Tara) de indicatorii numerici.
    df = pd.read_csv(cale_csv)
    cols = [c for c in df.columns if c not in ["Cod_Tara", "Tara"]]

    # Tratam preventiv eventualele valori lipsa inlocuindu-le cu media pe coloana.
    for col in cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].mean())

    # X este matricea datelor brute (27 x 8), iar Z este matricea standardizata (medie 0, abatere 1).
    X = df[cols].to_numpy(dtype=float)
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    return df, cols, X, Z


def construieste_ierarhie(Z, metoda="ward"):
    # Construim matricea de jonctiuni (n-1 randuri x 4 coloane) folosind metoda ierarhica aleasa.
    h = linkage(Z, method=metoda)
    df_ierarhie = pd.DataFrame(
        h,
        columns=["Cluster_1", "Cluster_2", "Distanta_Agregare", "Efectiv_Nou"]
    )
    return h, df_ierarhie


def determinare_partitie_optimala_elbow(h):
    # Algoritmul Elbow aplicat diferentelor dintre distantele de agregare consecutive (NU folosim inertia).
    # distante este coloana 2 din matricea de linkage (distantele la care se unesc clusterii la fiecare pas).
    # diferente = d[i+1] - d[i] masoara saltul de distanta dintre doua jonctiuni consecutive.
    distante = h[:, 2]
    diferente = distante[1:] - distante[:-1]
    p = len(h)  # numar total de jonctiuni = n - 1 = 26

    # idx_max indica pozitia saltului maxim; numarul optim de clusteri este k_opt = p - idx_max.
    idx_max = int(np.argmax(diferente))
    k_opt = p - idx_max
    prag_taiere = float((distante[idx_max] + distante[idx_max + 1]) / 2.0)

    tabel_elbow = pd.DataFrame({
        "Pas_Jonctiune": np.arange(1, p),
        "Nr_Clusteri_k": p - np.arange(0, p - 1),
        "Distanta_Curenta": distante[:-1],
        "Distanta_Urmatoare": distante[1:],
        "Diferenta_Consecutiva": diferente
    })
    return k_opt, prag_taiere, tabel_elbow


def calculeaza_prag_pentru_k(h, k):
    # Calculam inaltimea de taiere pe dendrograma (media dintre distanta dinainte si de dupa k clusteri).
    distante = h[:, 2]
    p = len(h)
    idx = p - k
    return float((distante[idx] + distante[idx + 1]) / 2.0)


def extrage_partitie(df, Z, h, k, cols):
    # Taiem ierarhia la k clusteri; ravel() transforma rezultatul in vector 1D, + 1 numeroteaza de la 1 la k.
    etichete = cut_tree(h, n_clusters=k).ravel() + 1

    # Calculam scorul Silhouette global si scorul Silhouette individual pentru fiecare tara.
    scor_sil_global = float(silhouette_score(Z, etichete))
    scoruri_sil_instante = silhouette_samples(Z, etichete)

    # Tabelul cu componenta partitiei (tara, clusterul asignat si scorul Silhouette propriu).
    df_partitie = df[["Cod_Tara", "Tara"]].copy()
    df_partitie["Cluster"] = etichete
    df_partitie["Silhouette"] = scoruri_sil_instante

    # Calculam profilurile medii in unitatile originale ale indicatorilor, efectivul si Silhouette mediu pe cluster.
    df_complet = df.copy()
    df_complet["Cluster"] = etichete
    profiluri = df_complet.groupby("Cluster")[cols].mean()
    profiluri["Efectiv"] = df_complet.groupby("Cluster").size()
    profiluri["Silhouette_Mediu"] = df_partitie.groupby("Cluster")["Silhouette"].mean()

    return etichete, scor_sil_global, df_partitie, profiluri, df_complet


def calculeaza_pca(Z, cols):
    # Aplicam PCA pe datele standardizate Z pentru a proiecta tarile in primele doua axe principale (PC1, PC2).
    pca = PCA(n_components=2)
    scoruri_pca = pca.fit_transform(Z)
    var_explicata = pca.explained_variance_ratio_ * 100

    # Corelatii factoriale (loadings) pentru a putea interpreta axele PC1 si PC2 in documentatie.
    corelatii_pca = pd.DataFrame(
        pca.components_.T * np.sqrt(pca.explained_variance_),
        index=cols,
        columns=["PC1", "PC2"]
    )
    return scoruri_pca, var_explicata, corelatii_pca


def compara_metode_ierarhice(Z, metode=("ward", "complete", "average"), ks=(2, 3, 4, 5)):
    # Tabel comparativ cu scorurile Silhouette pentru diferite metode de agregare si valori ale lui k.
    rezultate = []
    for met in metode:
        h_temp = linkage(Z, method=met)
        for k in ks:
            lab = cut_tree(h_temp, n_clusters=k).ravel() + 1
            scor = float(silhouette_score(Z, lab))
            rezultate.append({"Metoda": met, "k": k, "Silhouette_Global": scor})
    return pd.DataFrame(rezultate)

def incarca_harta_europa(cale_geojson):
    # Descarcam o singura data granita tarilor europene din serviciul oficial Eurostat GISCO
    # si o salvam local in data_in/ pentru rulari rapide si offline ulterior.
    if not cale_geojson.exists():
        descarcat = False
        for url in URL_HARTA_GISCO:
            try:
                print(f"Descarc harta Europei din Eurostat GISCO ({url.split('/')[-1]})...")
                urllib.request.urlretrieve(url, cale_geojson)
                descarcat = True
                break
            except Exception as err:
                print(f"Nu am putut descarca de la {url}: {err}")
        if not descarcat:
            raise RuntimeError("Nu s-a putut descarca fisierul GeoJSON cu harta Europei.")

    gdf = gpd.read_file(cale_geojson)

    # Identificam coloana cu codul tarii (in Eurostat GISCO este CNTR_ID, identic cu Cod_Tara din CSV).
    if "CNTR_ID" in gdf.columns:
        gdf["Cod_Tara"] = gdf["CNTR_ID"].astype(str)
    elif "ISO_A2" in gdf.columns:
        gdf["Cod_Tara"] = gdf["ISO_A2"].astype(str)
    gdf["Cod_Tara"] = gdf["Cod_Tara"].replace({"GR": "EL"})

    # Decupam strict Europa continentala + Cipru + Malta (eliminam teritoriile de peste mari,
    # precum Guyana Franceza sau Insulele Canare) si proiectam in EPSG:3035 (proiectia oficiala UE).
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=4326)
    else:
        gdf = gdf.to_crs(epsg=4326)

    chenar_europa = box(-12.0, 34.0, 36.0, 71.5)
    gdf_europa = gpd.clip(gdf, chenar_europa).to_crs(epsg=3035)
    return gdf_europa