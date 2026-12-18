from pathlib import Path
import pandas as pd
from functii import (
    incarca_si_pregateste_date,
    construieste_ierarhie,
    determinare_partitie_optimala_elbow,
    calculeaza_prag_pentru_k,
    extrage_partitie,
    calculeaza_pca,
    compara_metode_ierarhice,
    incarca_harta_europa
)
from grafice import (
    grafic_elbow_diferente,
    grafic_dendrograma,
    grafic_silhouette,
    grafic_pca_clusteri,
    grafic_histograme_clusteri,
    grafic_harta_clusteri
)

# Configurarea cailor catre fisierele proiectului
ROOT = Path(__file__).resolve().parent
DATA_IN = ROOT / "data_in"
DATA_OUT = ROOT / "data_out"
GRAPHICS = ROOT / "graphics"
DATA_OUT.mkdir(exist_ok=True)
GRAPHICS.mkdir(exist_ok=True)

FISIER_INTRARE = DATA_IN / "date_ue_energie_esg_2023.csv"


def main():
    # 1. Incarcare date, statistici descriptive si standardizare
    df, cols, X, Z = incarca_si_pregateste_date(FISIER_INTRARE)
    print(f"Date incarcate: {df.shape[0]} tari, {len(cols)} indicatori.")

    df[cols].describe().to_csv(DATA_OUT / "statistici_descriptive.csv")
    pd.DataFrame(Z, index=df["Tara"], columns=cols).to_csv(DATA_OUT / "date_standardizate.csv")

    # 2. Comparatie orientativa intre metodele ierarhice (Ward, Complete, Average)
    df_comp = compara_metode_ierarhice(Z)
    df_comp.to_csv(DATA_OUT / "comparatie_metode_silhouette.csv", index=False)

    # 3. Construire ierarhie principala cu metoda Ward
    h, df_ierarhie = construieste_ierarhie(Z, metoda="ward")
    df_ierarhie.to_csv(DATA_OUT / "ierarhie_ward.csv", index=False)

    # 4. Determinarea partitiei optimale prin algoritmul Elbow pe diferentele distantelor consecutive
    k_opt, prag_opt, tabel_elbow = determinare_partitie_optimala_elbow(h)
    tabel_elbow.to_csv(DATA_OUT / "elbow_diferente.csv", index=False)
    grafic_elbow_diferente(tabel_elbow, k_opt, GRAPHICS / "elbow_diferente.png")
    print(f"\nPartitia optimala (Elbow pe diferente de distante): k = {k_opt} (prag taiere = {prag_opt:.3f})")

    # 5. Definirea celei de-a doua partitii (k = 4 ofera o separare clara a blocului nordico-baltic)
    k_alt = 4 if k_opt != 4 else 3
    prag_alt = calculeaza_prag_pentru_k(h, k_alt)
    print(f"Partitia alternativa aleasa: k = {k_alt} (prag taiere = {prag_alt:.3f})")

    # 6. Calculul axelor principale PCA pentru reprezentarea 2D a ambelor partitii
    scoruri_pca, var_explicata, corelatii_pca = calculeaza_pca(Z, cols)
    corelatii_pca.to_csv(DATA_OUT / "corelatii_pca_axe.csv")
    print(f"Varianta explicata de primele 2 axe PCA: PC1 = {var_explicata[0]:.2f}%, PC2 = {var_explicata[1]:.2f}% (Total = {var_explicata.sum():.2f}%)")

    # 7. Generarea tuturor tabelelor si graficelor obligatorii pentru FIECARE partitie
    partitii_de_analizat = [
        ("optimala", "Partitia Optimala", k_opt, prag_opt),
        ("alternativa", "Partitia Alternativa", k_alt, prag_alt)
    ]

    gdf_europa = incarca_harta_europa(DATA_IN / "europa_gisco.geojson")

    for tag, titlu, k_val, prag_val in partitii_de_analizat:
        _, sil_global, df_part, profiluri, df_complet = extrage_partitie(df, Z, h, k_val, cols)

        # Export CSV: componenta partitiei (cu Silhouette individual) si profilurile medii pe clusteri
        df_part.sort_values(["Cluster", "Silhouette"], ascending=[True, False]).to_csv(
            DATA_OUT / f"componenta_partitie_{tag}_k{k_val}.csv", index=False
        )
        profiluri.to_csv(DATA_OUT / f"profiluri_partitie_{tag}_k{k_val}.csv")

        # Generare cele 4 grafice obligatorii per partitie
        grafic_dendrograma(
            h, df["Tara"].tolist(), prag_val, k_val, titlu,
            GRAPHICS / f"dendrograma_{tag}_k{k_val}.png"
        )
        grafic_silhouette(
            df_part, sil_global, k_val, titlu,
            GRAPHICS / f"silhouette_{tag}_k{k_val}.png"
        )
        grafic_pca_clusteri(
            scoruri_pca, var_explicata, df_part, k_val, titlu,
            GRAPHICS / f"pca_clusteri_{tag}_k{k_val}.png"
        )
        grafic_histograme_clusteri(
            df_complet, cols, k_val, titlu,
            GRAPHICS / f"histograme_{tag}_k{k_val}.png"
        )
        grafic_harta_clusteri(
            gdf_europa, df_part, k_val, titlu,
            GRAPHICS / f"harta_clusteri_{tag}_k{k_val}.png"
        )

        # Afisare rezumat in consola
        print(f"\n================ {titlu.upper()} (k = {k_val}) ================")
        print(f"Scor Silhouette global: {sil_global:.4f}")
        for c, grp in df_part.groupby("Cluster"):
            print(f"  Cluster {c} ({len(grp)} tari, Sil mediu = {grp['Silhouette'].mean():.3f}): {', '.join(grp['Tara'].tolist())}")
        print("\nMedii pe cluster (unitati originale):")
        print(profiluri.round(2))

    print("\nToate tabelele au fost salvate in data_out/ si graficele in graphics/.")


if __name__ == "__main__":
    main()