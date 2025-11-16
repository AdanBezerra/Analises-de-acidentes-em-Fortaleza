import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout="wide")

@st.cache_data
def carregar():
    df = pd.read_csv("C:\\Users\\adanb\\OneDrive\\Desktop\\Big Data\\src\\assets\\datasets\\dados_todos_acidentes_tratados.csv", encoding="utf-8", sep=",")
    df['Data'] = pd.to_datetime(df.get('Data', pd.Series()), errors="coerce", infer_datetime_format=True)
    df['Hora'] = df.get('Horário', pd.Series()).astype(str).str.slice(0,2).str.zfill(2)
    return df

df = carregar()

st.title("🚨 Dashboard Interativo de Acidentes")

# filtros lateral
st.sidebar.header("Filtros")
municipios = st.sidebar.multiselect("Municipio", options=sorted(df.get("Municipio", pd.Series()).dropna().unique()), default=None)

if municipios:
    df = df[df["Municipio"].isin(municipios)]

col1, col2 = st.columns(2)

with col1:
    st.subheader("Acidentes por Hora")
    df_horas = df['Hora'].value_counts().sort_index().reset_index()
    df_horas.columns = ['Hora', 'Quantidade']
    fig1 = px.bar(df_horas, x='Hora', y='Quantidade', title='Acidentes por Hora do Dia')
    st.plotly_chart(fig1, use_container_width=True)

    st.subheader("Top Municipios")
    df_munic = df['Municipio'].value_counts().head(20).reset_index()
    df_munic.columns = ['Municipio', 'Quantidade']
    fig3 = px.bar(df_munic, x='Municipio', y='Quantidade', title='Top Municípios com Mais Acidentes')
    st.plotly_chart(fig3, use_container_width=True)

with col2:
    st.subheader("Acidentes por Dia da Semana")
    df_semana = df['Dia da Semana'].value_counts().reset_index()
    df_semana.columns = ['Dia', 'Quantidade']
    fig2 = px.bar(df_semana, x='Dia', y='Quantidade', title='Acidentes por Dia da Semana')
    st.plotly_chart(fig2, use_container_width=True)

st.subheader("Mapa de acidentes")
if 'Latitude' in df.columns and 'Longitude' in df.columns:
    fig4 = px.scatter_mapbox(df.dropna(subset=['Latitude','Longitude']), lat='Latitude', lon='Longitude', hover_name='Municipio', zoom=6, height=600)
    fig4.update_layout(mapbox_style='open-street-map')
    st.plotly_chart(fig4, use_container_width=True)
else:
    st.info("Latitude/Longitude ausentes - mapa indisponível")

st.markdown("---")
st.subheader("Tabela de dados (amostra)")
st.dataframe(df.head(200))
