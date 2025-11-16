import os
import warnings
from collections import Counter

import pandas as pd
import numpy as np
import folium
from folium.plugins import HeatMap, HeatMapWithTime
import matplotlib.pyplot as plt
from tqdm import tqdm

# Machine learning
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings("ignore")

# -----------------------------
# Configurações
# -----------------------------
CSV_FILE = "dados_todos_acidentes_tratados.csv"
OUTPUT_DIR = "output"
DASHBOARD_FILE = "dashboard.py"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# Funções utilitárias
# -----------------------------

def carregar_dados(path=CSV_FILE):
    print("📥 Carregando CSV...", path)
    df = pd.read_csv(path, encoding="utf-8", sep=",", low_memory=False)
    print("Colunas encontradas:", df.columns.tolist())
    return df


def remover_duplicadas(df):
    duplicadas = [c for c in df.columns if ".1" in c and c.split(".1")[0] in df.columns]
    for c in duplicadas:
        print(f"Removendo coluna duplicada: {c}")
        df = df.drop(columns=[c])
    return df


def conversao_datas(df, coluna="Data"):
    """Converte a coluna de datas tentando vários formatos comuns.
    Retorna df com coluna convertida (datetime) e número de inconversíveis.
    """
    if coluna not in df.columns:
        print(f"Coluna '{coluna}' não encontrada — pulando conversão de datas.")
        return df

    s = df[coluna].astype(str).copy()

    # tentativas em ordem: ISO, d/m/Y, d-m-Y, m/d/Y
    formatos = ["%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d"]

    convertido = pd.to_datetime(s, errors="coerce", infer_datetime_format=True)

    # se muitos NA, tentar formatos específicos
    na_ratio = convertido.isna().mean()
    if na_ratio > 0.05:
        for fmt in formatos:
            test = pd.to_datetime(s, format=fmt, errors="coerce")
            mask = test.notna() & convertido.isna()
            convertido.loc[mask] = test.loc[mask]

    df[coluna] = convertido
    n_na = df[coluna].isna().sum()
    print(f"Datas convertidas — {n_na} valores inválidos (coerced).")
    return df


def filtrar_coordenadas(df):
    if "Latitude" in df.columns and "Longitude" in df.columns:
        df = df[pd.to_numeric(df["Latitude"], errors="coerce").notna() & pd.to_numeric(df["Longitude"], errors="coerce").notna()].copy()
        df["Latitude"] = df["Latitude"].astype(float)
        df["Longitude"] = df["Longitude"].astype(float)
        print(f"Registros após filtro de coordenadas: {len(df)}")
    else:
        print("Colunas Latitude/Longitude não encontradas — não será possível criar mapas de pontos/heatmaps.")
    return df

# -----------------------------
# Mapas Folium
# -----------------------------

def criar_mapa_pontos(df, arquivo=os.path.join(OUTPUT_DIR, "mapa_acidentes.html")):
    if df.empty or "Latitude" not in df.columns:
        print("Não há dados de localização para gerar mapa de pontos.")
        return None

    m = folium.Map(location=[df["Latitude"].mean(), df["Longitude"].mean()], zoom_start=7, tiles="OpenStreetMap")

    for _, row in df.iterrows():
        popup_text = ""
        if "Municipio" in row:
            popup_text += str(row.get("Municipio", ""))
        if "Data" in row and pd.notna(row["Data"]):
            try:
                popup_text += " - " + str(row["Data"].date())
            except Exception:
                pass
        folium.CircleMarker(location=[row["Latitude"], row["Longitude"]], radius=3, popup=popup_text, fill=True).add_to(m)

    m.save(arquivo)
    print(f"✔ Mapa de pontos salvo: {arquivo}")
    return arquivo


def criar_heatmap(df, arquivo=os.path.join(OUTPUT_DIR, "mapa_acidentes_heatmap.html"), radius=9, blur=15):
    if df.empty or "Latitude" not in df.columns:
        print("Não há dados de localização para gerar heatmap.")
        return None

    heat_data = df[["Latitude", "Longitude"]].dropna().values.tolist()
    m = folium.Map(location=[df["Latitude"].mean(), df["Longitude"].mean()], zoom_start=7)
    HeatMap(heat_data, radius=radius, blur=blur).add_to(m)
    m.save(arquivo)
    print(f"✔ Heatmap salvo: {arquivo}")
    return arquivo


def criar_heatmap_temporal(df, arquivo=os.path.join(OUTPUT_DIR, "heatmap_temporal_horas.html")):
    if df.empty or "Latitude" not in df.columns:
        print("Não há dados de localização para gerar heatmap temporal.")
        return None

    if "Horário" not in df.columns:
        print("Coluna 'Horário' não encontrada — heatmap temporal não pode ser criado.")
        return None

    # criar coluna Hora com 2 dígitos
    df = df.copy()
    df["Hora"] = df["Horário"].astype(str).str.slice(0, 2).str.zfill(2)
    horas_unicas = sorted(df["Hora"].unique())

    heatmap_dados = []
    index = []
    for h in horas_unicas:
        subset = df[df["Hora"] == h]
        pontos = subset[["Latitude", "Longitude"]].dropna().values.tolist()
        heatmap_dados.append(pontos)
        index.append(h)

    m = folium.Map(location=[df["Latitude"].mean(), df["Longitude"].mean()], zoom_start=7)
    HeatMapWithTime(heatmap_dados, index=index, auto_play=False, max_opacity=0.8, radius=8).add_to(m)
    m.save(arquivo)
    print(f"✔ Heatmap temporal salvo: {arquivo}")
    return arquivo

# -----------------------------
# Gráficos Matplotlib
# -----------------------------

def criar_graficos(df):
    print("📊 Criando gráficos (matplotlib)...")

    # garantir coluna Hora
    if "Horário" in df.columns:
        df["Hora"] = df["Horário"].astype(str).str.slice(0, 2).str.zfill(2)
    else:
        df["Hora"] = np.nan

    # 1. Dia da semana
    if "Dia da Semana" in df.columns:
        plt.figure(figsize=(10, 5))
        # tentar ordenar dias se estiver no padrão português
        ordem = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta", "Sábado", "Domingo"]
        try:
            serie = df["Dia da Semana"].value_counts().reindex(index=ordem, fill_value=0)
        except Exception:
            serie = df["Dia da Semana"].value_counts()
        serie.plot(kind="bar")
        plt.title("Acidentes por Dia da Semana")
        plt.xlabel("Dia")
        plt.ylabel("Quantidade")
        plt.tight_layout()
        arquivo = os.path.join(OUTPUT_DIR, "grafico_dia_semana.png")
        plt.savefig(arquivo)
        plt.close()
        print(" -", arquivo)

    # 2. Horário (barras)
    if df["Hora"].notna().any():
        plt.figure(figsize=(12, 6))
        df["Hora"].value_counts().sort_index().plot(kind="bar")
        plt.title("Quantidade de Acidentes por Hora do Dia")
        plt.xlabel("Hora (00–23)")
        plt.ylabel("Quantidade")
        plt.tight_layout()
        arquivo = os.path.join(OUTPUT_DIR, "grafico_horario.png")
        plt.savefig(arquivo)
        plt.close()
        print(" -", arquivo)

    # 3. Top municípios
    if "Municipio" in df.columns:
        plt.figure(figsize=(12, 6))
        df["Municipio"].value_counts().head(15).plot(kind="bar")
        plt.title("Top 15 Municípios com Mais Acidentes")
        plt.xlabel("Município")
        plt.ylabel("Quantidade")
        plt.tight_layout()
        arquivo = os.path.join(OUTPUT_DIR, "grafico_municipios_top15.png")
        plt.savefig(arquivo)
        plt.close()
        print(" -", arquivo)

    # 4. Top locais (Lugar)
    if "Lugar" in df.columns:
        plt.figure(figsize=(12, 6))
        df["Lugar"].value_counts().head(15).plot(kind="bar")
        plt.title("Top 15 Locais com Mais Acidentes")
        plt.xlabel("Local")
        plt.ylabel("Quantidade")
        plt.tight_layout()
        arquivo = os.path.join(OUTPUT_DIR, "grafico_locais_top15.png")
        plt.savefig(arquivo)
        plt.close()
        print(" -", arquivo)

    # 5. Evolução horária (linha)
    if df["Hora"].notna().any():
        plt.figure(figsize=(12, 6))
        df["Hora"].value_counts().sort_index().plot(kind="line", marker="o")
        plt.title("Evolução de Acidentes ao Longo do Dia")
        plt.xlabel("Hora")
        plt.ylabel("Quantidade")
        plt.grid(True)
        plt.tight_layout()
        arquivo = os.path.join(OUTPUT_DIR, "grafico_evolucao_horaria.png")
        plt.savefig(arquivo)
        plt.close()
        print(" -", arquivo)

# -----------------------------
# Análise estatística descritiva
# -----------------------------

def analise_estatistica(df):
    print("\n📈 Iniciando análise estatística descritiva...")
    relatorio = []

    relatorio.append(("Total de registros", len(df)))

    if "Dia da Semana" in df.columns:
        relatorio.append(("Acidentes por Dia da Semana", df["Dia da Semana"].value_counts().to_dict()))

    if "Hora" in df.columns:
        relatorio.append(("Acidentes por Hora", df["Hora"].value_counts().sort_index().to_dict()))

    if "Municipio" in df.columns:
        relatorio.append(("Top municipios (10)", df["Municipio"].value_counts().head(10).to_dict()))

    if "Lugar" in df.columns:
        relatorio.append(("Top locais (10)", df["Lugar"].value_counts().head(10).to_dict()))

    if "Idade" in df.columns:
        try:
            idades = pd.to_numeric(df["Idade"], errors="coerce")
            relatorio.append(("Estatísticas de Idade", idades.describe().to_dict()))
        except Exception:
            pass

    # Salvar relatório resumo em CSV simples
    resumo = {}
    for k, v in relatorio:
        resumo[k] = v

    resumo_file = os.path.join(OUTPUT_DIR, "resumo_estatistico.csv")
    # salvar como texto legível em CSV (coluna chave/valor)
    with open(resumo_file, "w", encoding="utf-8") as f:
        f.write("chave,valor\n")
        for k, v in resumo.items():
            f.write(f'"{k}","{str(v)}"\n')

    print(f"✔ Resumo estatístico salvo: {resumo_file}")
    return resumo

# -----------------------------
# Modelo preditivo (RandomForest)
# -----------------------------

def treinar_modelo_previsorio(df):
    print("\n🤖 Treinando modelo preditivo de risco (RandomForest)...")

    # Preparação
    dados = df.copy()
    if "Horário" not in dados.columns:
        print("Coluna 'Horário' inexistente — impossível treinar modelo")
        return None

    dados["Hora"] = dados["Horário"].astype(str).str.slice(0, 2).str.zfill(2)

    # Features candidatas (apenas as que existem)
    possiveis = ["Municipio", "Lugar", "Dia da Semana", "Fase do Dia", "Tipo de Pista", "Sexo", "Idade"]
    features = [c for c in possiveis if c in dados.columns]

    if not features:
        print("Nenhuma feature categórica disponível para treinar modelo.")
        return None

    # Remover linhas com NA em features/target
    dados = dados.dropna(subset=features + ["Hora"]).reset_index(drop=True)
    if len(dados) < 50:
        print("Poucos registros após limpeza — não é recomendado treinar modelo (<50).")
        return None

    label_encoders = {}
    X = pd.DataFrame()

    for col in features:
        if pd.api.types.is_numeric_dtype(dados[col]):
            X[col] = pd.to_numeric(dados[col], errors="coerce").fillna(-1)
        else:
            le = LabelEncoder()
            X[col] = le.fit_transform(dados[col].astype(str))
            label_encoders[col] = le

    le_target = LabelEncoder()
    y = le_target.fit_transform(dados["Hora"].astype(str))

    # Treino/teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    modelo = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    modelo.fit(X_train, y_train)
    acc = modelo.score(X_test, y_test)
    print(f"Acurácia no conjunto de teste: {acc:.3f}")

    # Importância
    importancias = pd.DataFrame({"feature": X.columns, "importance": modelo.feature_importances_}).sort_values(by="importance", ascending=False)
    importancias_file = os.path.join(OUTPUT_DIR, "importancia_variaveis_modelo.csv")
    importancias.to_csv(importancias_file, index=False, encoding="utf-8")
    print(f"✔ Importâncias salvas: {importancias_file}")

    # Prever hora de maior risco por município (exemplo simples)
    if "Municipio" in dados.columns:
        municipios = dados["Municipio"].unique()
        previsoes = []
        for m in municipios:
            # criar exemplo com modos das outras features
            exemplo = {}
            for col in features:
                if col == "Municipio":
                    val = m
                else:
                    val = dados[col].mode().iloc[0]
                if col in label_encoders:
                    exemplo[col] = label_encoders[col].transform([str(val)])[0]
                else:
                    try:
                        exemplo[col] = float(val)
                    except Exception:
                        exemplo[col] = -1
            exemplo_df = pd.DataFrame([exemplo])
            pred = modelo.predict(exemplo_df)[0]
            hora_prev = le_target.inverse_transform([pred])[0]
            previsoes.append((m, hora_prev))

        previsoes_df = pd.DataFrame(previsoes, columns=["Municipio", "Hora_de_maior_risco"]) 
        previsoes_file = os.path.join(OUTPUT_DIR, "previsoes_risco_municipios.csv")
        previsoes_df.to_csv(previsoes_file, index=False, encoding="utf-8")
        print(f"✔ Previsões de risco salvas: {previsoes_file}")

    return {
        "modelo": modelo,
        "label_encoders": label_encoders,
        "le_target": le_target,
        "importancias_file": importancias_file
    }

# -----------------------------
# Gerar dashboard Streamlit (arquivo separado)
# -----------------------------

def gerar_arquivo_dashboard(csv_path=CSV_FILE, out_file=DASHBOARD_FILE):
    print(f"Gerando arquivo de dashboard Streamlit: {out_file}")
    # Construímos o conteúdo do dashboard usando uma string "crua" sem f-strings
    conteudo = (
        "import streamlit as st\n"
        "import pandas as pd\n"
        "import plotly.express as px\n"
        "\n"
        "st.set_page_config(layout=\"wide\")\n"
        "\n"
        "@st.cache_data\n"
        "def carregar():\n"
        "    df = pd.read_csv(\"" + csv_path.replace('\\', '\\\\') + "\", encoding=\"utf-8\", sep=\",\")\n"
        "    df['Data'] = pd.to_datetime(df.get('Data', pd.Series()), errors=\"coerce\", infer_datetime_format=True)\n"
        "    df['Hora'] = df.get('Horário', pd.Series()).astype(str).str.slice(0,2).str.zfill(2)\n"
        "    return df\n"
        "\n"
        "df = carregar()\n"
        "\n"
        "st.title(\"🚨 Dashboard Interativo de Acidentes\")\n"
        "\n"
        "# filtros lateral\n"
        "st.sidebar.header(\"Filtros\")\n"
        "municipios = st.sidebar.multiselect(\"Municipio\", options=sorted(df.get(\"Municipio\", pd.Series()).dropna().unique()), default=None)\n"
        "\n"
        "if municipios:\n"
        "    df = df[df[\"Municipio\"].isin(municipios)]\n"
        "\n"
        "col1, col2 = st.columns(2)\n"
        "\n"
        "with col1:\n"
        "    st.subheader(\"Acidentes por Hora\")\n"
        "    df_horas = df['Hora'].value_counts().sort_index().reset_index()\n"
        "    df_horas.columns = ['Hora', 'Quantidade']\n"
        "    fig1 = px.bar(df_horas, x='Hora', y='Quantidade', title='Acidentes por Hora do Dia')\n"
        "    st.plotly_chart(fig1, use_container_width=True)\n"
        "\n"
        "    st.subheader(\"Top Municipios\")\n"
        "    df_munic = df['Municipio'].value_counts().head(20).reset_index()\n"
        "    df_munic.columns = ['Municipio', 'Quantidade']\n"
        "    fig3 = px.bar(df_munic, x='Municipio', y='Quantidade', title='Top Municípios com Mais Acidentes')\n"
        "    st.plotly_chart(fig3, use_container_width=True)\n"
        "\n"
        "with col2:\n"
        "    st.subheader(\"Acidentes por Dia da Semana\")\n"
        "    df_semana = df['Dia da Semana'].value_counts().reset_index()\n"
        "    df_semana.columns = ['Dia', 'Quantidade']\n"
        "    fig2 = px.bar(df_semana, x='Dia', y='Quantidade', title='Acidentes por Dia da Semana')\n"
        "    st.plotly_chart(fig2, use_container_width=True)\n"
        "\n"
        "st.subheader(\"Mapa de acidentes\")\n"
        "if 'Latitude' in df.columns and 'Longitude' in df.columns:\n"
        "    fig4 = px.scatter_mapbox(df.dropna(subset=['Latitude','Longitude']), lat='Latitude', lon='Longitude', hover_name='Municipio', zoom=6, height=600)\n"
        "    fig4.update_layout(mapbox_style='open-street-map')\n"
        "    st.plotly_chart(fig4, use_container_width=True)\n"
        "else:\n"
        "    st.info(\"Latitude/Longitude ausentes - mapa indisponível\")\n"
        "\n"
        "st.markdown(\"---\")\n"
        "st.subheader(\"Tabela de dados (amostra)\")\n"
        "st.dataframe(df.head(200))\n"
    )

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(conteudo)

    print(f"✔ Arquivo criado: {out_file}")
    return out_file

# -----------------------------
# Main
# -----------------------------

def main():
    df = carregar_dados()
    df = remover_duplicadas(df)
    df = conversao_datas(df, coluna="Data")
    df = filtrar_coordenadas(df)

    # Mapas
    criar_mapa_pontos(df, arquivo=os.path.join(OUTPUT_DIR, "mapa_acidentes.html"))
    criar_heatmap(df, arquivo=os.path.join(OUTPUT_DIR, "mapa_acidentes_heatmap.html"))
    criar_heatmap_temporal(df, arquivo=os.path.join(OUTPUT_DIR, "heatmap_temporal_horas.html"))

    # Gráficos
    criar_graficos(df)

    # Análise
    resumo = analise_estatistica(df)

    # Modelo
    resultado_modelo = treinar_modelo_previsorio(df)

    # Gerar dashboard file
    gerar_arquivo_dashboard(csv_path=CSV_FILE, out_file=DASHBOARD_FILE)

    print("\n🎉 Execução concluída. Todos os arquivos foram gerados na pasta:", OUTPUT_DIR)
    print("- Para abrir o dashboard interativo: streamlit run", DASHBOARD_FILE)


if __name__ == "__main__":
    main()
