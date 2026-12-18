import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram
from matplotlib.patches import Patch

PALETA = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def grafic_elbow_diferente(tabel_elbow, k_opt, cale_salvare):
    # Reprezentam grafic diferentele dintre distantele consecutive de agregare (ultimele 10 salturi).
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sub = tabel_elbow.tail(10)

    ax.plot(
        sub["Nr_Clusteri_k"],
        sub["Diferenta_Consecutiva"],
        marker="o",
        linewidth=2,
        color="#1f77b4"
    )
    val_opt = sub.loc[sub["Nr_Clusteri_k"] == k_opt, "Diferenta_Consecutiva"].values[0]
    ax.scatter(
        [k_opt], [val_opt],
        color="#d62728", s=110, zorder=5,
        label=f"Optim Elbow: k = {k_opt} (salt = {val_opt:.2f})"
    )

    ax.set_title("Algoritmul Elbow - Diferente intre distantele de agregare consecutive")
    ax.set_xlabel("Numar de clusteri (k)")
    ax.set_ylabel("Diferenta distante consecutive (d[i+1] - d[i])")
    ax.set_xticks(sub["Nr_Clusteri_k"])
    ax.invert_xaxis()
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(cale_salvare, dpi=160)
    plt.close(fig)


def grafic_dendrograma(h, etichete_tari, prag, k, titlu_partitie, cale_salvare):
    # Desenam dendrograma Ward si linia orizontala corespunzatoare pragului de taiere pentru k clusteri.
    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(
        h,
        labels=etichete_tari,
        color_threshold=prag,
        leaf_rotation=45,
        leaf_font_size=9,
        ax=ax
    )
    ax.axhline(
        y=prag, color="#d62728", linestyle="--", linewidth=1.5,
        label=f"Prag taiere = {prag:.2f} (k = {k})"
    )
    ax.set_title(f"Dendrograma (Metoda Ward) - {titlu_partitie} (k = {k})")
    ax.set_xlabel("State membre UE")
    ax.set_ylabel("Distanta de agregare (Ward)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(cale_salvare, dpi=160)
    plt.close(fig)


def grafic_silhouette(df_partitie, scor_global, k, titlu_partitie, cale_salvare):
    # Reprezentam coeficientii Silhouette individuali ca bare orizontale grupate pe clusteri.
    fig, ax = plt.subplots(figsize=(9, 6.5))
    y_lower = 0
    yticks = []
    ylabels = []

    for c in sorted(df_partitie["Cluster"].unique()):
        sub = df_partitie[df_partitie["Cluster"] == c].sort_values("Silhouette")
        vals = sub["Silhouette"].to_numpy()
        tari = sub["Tara"].to_numpy()
        y_upper = y_lower + len(vals)
        culoare = PALETA[(c - 1) % len(PALETA)]

        ax.barh(
            range(y_lower, y_upper),
            vals,
            height=0.78,
            color=culoare,
            alpha=0.88,
            label=f"Cluster {c} (n={len(vals)})"
        )
        for idx_y, nume_t in zip(range(y_lower, y_upper), tari):
            yticks.append(idx_y)
            ylabels.append(nume_t)
        y_lower = y_upper + 2

    ax.axvline(
        x=scor_global, color="#d62728", linestyle="--", linewidth=1.5,
        label=f"Silhouette global = {scor_global:.3f}"
    )
    ax.axvline(x=0, color="black", linewidth=0.8)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_title(f"Graficul Silhouette - {titlu_partitie} (k = {k})")
    ax.set_xlabel("Coeficient Silhouette s(i)")
    ax.set_ylabel("Tari grupate pe clusteri")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(cale_salvare, dpi=160)
    plt.close(fig)


def grafic_pca_clusteri(scoruri_pca, var_explicata, df_partitie, k, titlu_partitie, cale_salvare):
    # Plotam instantele in primele doua axe principale (PC1, PC2), colorate in functie de cluster.
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for c in sorted(df_partitie["Cluster"].unique()):
        masca = (df_partitie["Cluster"] == c).to_numpy()
        culoare = PALETA[(c - 1) % len(PALETA)]
        ax.scatter(
            scoruri_pca[masca, 0],
            scoruri_pca[masca, 1],
            color=culoare,
            s=85,
            alpha=0.88,
            edgecolors="black",
            linewidth=0.6,
            label=f"Cluster {c}"
        )
        for i in np.where(masca)[0]:
            ax.annotate(
                df_partitie.iloc[i]["Tara"],
                (scoruri_pca[i, 0], scoruri_pca[i, 1]),
                xytext=(5, 4),
                textcoords="offset points",
                fontsize=8
            )

    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.margins(x=0.14, y=0.08)
    ax.set_title(f"Instante pe clusteri in primele doua axe principale (PCA) - {titlu_partitie} (k = {k})")
    ax.set_xlabel(f"PC1 ({var_explicata[0]:.2f}% varianta explicata)")
    ax.set_ylabel(f"PC2 ({var_explicata[1]:.2f}% varianta explicata)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(cale_salvare, dpi=160)
    plt.close(fig)


def grafic_histograme_clusteri(df_complet, cols, k, titlu_partitie, cale_salvare):
    # Reprezentam distributiile celor 8 indicatori pe clusteri folosind histograme stivuite (stacked).
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    clusteri = sorted(df_complet["Cluster"].unique())

    for idx, col in enumerate(cols):
        ax = axes[idx]
        date_pe_cluster = [df_complet.loc[df_complet["Cluster"] == c, col].to_numpy() for c in clusteri]
        culori = [PALETA[(c - 1) % len(PALETA)] for c in clusteri]
        etichete_leg = [f"Cluster {c}" for c in clusteri]

        ax.hist(
            date_pe_cluster,
            bins=7,
            stacked=True,
            color=culori,
            edgecolor="black",
            linewidth=0.6,
            alpha=0.88,
            label=etichete_leg
        )
        ax.set_title(col, fontsize=10)
        ax.set_ylabel("Nr. tari")
        ax.grid(axis="y", alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=8)

    fig.suptitle(f"Distributia indicatorilor pe clusteri - {titlu_partitie} (k = {k})", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(cale_salvare, dpi=160)
    plt.close(fig)


def grafic_harta_clusteri(gdf_europa, df_partitie, k, titlu_partitie, cale_salvare):
    # Asociem geometriile tarilor cu etichetele de cluster din partitia curenta.
    harta = gdf_europa.merge(df_partitie[["Cod_Tara", "Cluster"]], on="Cod_Tara", how="left")

    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    ax.set_facecolor("#f2f6fa")

    # Desenam statele non-UE pe fundal in gri deschis.
    harta[harta["Cluster"].isna()].plot(
        ax=ax,
        color="#e6e9ec",
        edgecolor="#b5bcc4",
        linewidth=0.6
    )

    # Desenam fiecare cluster folosind aceeasi paleta de culori ca in restul graficelor.
    elemente_legenda = []
    for c in sorted(df_partitie["Cluster"].unique()):
        culoare = PALETA[(c - 1) % len(PALETA)]
        sub = harta[harta["Cluster"] == c]
        sub.plot(
            ax=ax,
            color=culoare,
            edgecolor="#ffffff",
            linewidth=0.8
        )
        n_tari = int((df_partitie["Cluster"] == c).sum())
        elemente_legenda.append(
            Patch(facecolor=culoare, edgecolor="#333333", label=f"Cluster {c} (n = {n_tari})")
        )

    elemente_legenda.append(
        Patch(facecolor="#e6e9ec", edgecolor="#b5bcc4", label="State non-UE")
    )

    # Adaugam codurile tarilor UE in centrul celui mai mare poligon al fiecarei tari.
    eu_only = harta[harta["Cluster"].notna()]
    for _, rand in eu_only.iterrows():
        geom = rand.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "MultiPolygon":
            geom = max(geom.geoms, key=lambda g: g.area)
        pt = geom.representative_point()

        # Pentru tarile foarte mici (Malta, Luxemburg), adaugam un punct colorat ca sa fie vizibile clar.
        if rand["Cod_Tara"] in ("MT", "LU"):
            c_idx = int(rand["Cluster"])
            ax.scatter(
                pt.x, pt.y,
                color=PALETA[(c_idx - 1) % len(PALETA)],
                s=75, edgecolors="#111111", linewidth=0.8, zorder=4
            )

        offset_y = -11 if rand["Cod_Tara"] == "MT" else 0
        ax.annotate(
            rand["Cod_Tara"],
            xy=(pt.x, pt.y),
            xytext=(0, offset_y),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#111111",
            zorder=5,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", alpha=0.75, edgecolor="none")
        )

    ax.set_title(
        f"Harta UE pe clusteri (Metoda Ward) - {titlu_partitie} (k = {k})",
        fontsize=12.5,
        fontweight="bold",
        pad=12
    )
    ax.legend(handles=elemente_legenda, loc="upper left", frameon=True, facecolor="white", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
        spine.set_linewidth(0.8)

    fig.tight_layout()
    fig.savefig(cale_salvare, dpi=180)
    plt.close(fig)