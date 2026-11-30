"""DocFlow - interface Streamlit. Rodar com: streamlit run app.py"""
import json

import pandas as pd
import streamlit as st

import agent

st.set_page_config(page_title="DocFlow", page_icon="📄", layout="wide")
st.title("📄 DocFlow")
st.caption("Recebe qualquer documento, entende, extrai os dados e envia para o destino certo.")

with st.sidebar:
    st.subheader("Configuração")
    st.write(f"Modelo: `{agent.MODEL}`")
    agent.LIMITE_CONFIANCA = st.slider("Limite de confiança", 0.5, 1.0, agent.LIMITE_CONFIANCA, 0.01)
    agent.DIAS_URGENCIA = st.number_input("Dias para considerar urgente", 0, 60, agent.DIAS_URGENCIA)
    st.caption("Tipos configurados: " + ", ".join(agent.TIPOS))


def mostrar_resultado(res: dict):
    c = res["classificacao"]
    d = res["decisao_roteamento"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Tipo", c["tipo_documento"])
    col2.metric("Prioridade", c["prioridade"])
    col3.metric("Confiança", f"{c['score_confianca']:.0%}")
    col4.metric("Destino", d["destino"])

    if d["alerta_urgencia"]:
        st.error("🚨 Documento urgente: foi para a fila prioritária e gerou alerta.")
    if d["requer_auditoria_humana"]:
        st.warning("👀 Requer auditoria humana:\n\n" + "\n".join(f"- {m}" for m in d["motivos_auditoria"]))
    else:
        st.success("✅ Aprovado automaticamente.")

    st.write("**Justificativa:**", c["justificativa"])
    st.json(res)


aba1, aba2, aba3 = st.tabs(["Triagem", "Auditoria", "Histórico"])

# --------------------------- Triagem ---------------------------------------
with aba1:
    esq, dir_ = st.columns([1, 1])
    with esq:
        arquivo = st.file_uploader("Envie um documento", type=["pdf", "png", "jpg", "jpeg", "webp", "txt"])
        texto = st.text_area("...ou cole o texto do documento", height=150)
        if st.button("Processar", type="primary", disabled=not (arquivo or texto)):
            try:
                with st.spinner("Lendo, extraindo e validando..."):
                    if arquivo:
                        res = agent.processar(arquivo.name, dados=arquivo.getvalue())
                        nome = arquivo.name
                    else:
                        res = agent.processar("texto_colado.txt", texto=texto)
                        nome = "texto_colado.txt"
                    st.session_state["ultimo"] = (agent.salvar(nome, res), res)
            except Exception as e:
                st.error(f"Erro ao processar: {e}")
    with dir_:
        if "ultimo" in st.session_state:
            id_, res = st.session_state["ultimo"]
            st.caption(f"Registro #{id_}")
            mostrar_resultado(res)

# --------------------------- Auditoria -------------------------------------
with aba2:
    pendentes = agent.listar("pendente_auditoria")
    st.write(f"**{len(pendentes)}** documento(s) aguardando revisão")
    for item in pendentes:
        res = item["resultado"]
        titulo = f"#{item['id']} · {item['arquivo']} · {res['classificacao']['tipo_documento']}"
        with st.expander(titulo):
            for m in res["decisao_roteamento"]["motivos_auditoria"]:
                st.warning(m)
            editado = st.text_area(
                "Dados extraídos (edite se necessário)",
                json.dumps(res["dados_extraidos"], ensure_ascii=False, indent=2),
                key=f"ed_{item['id']}",
                height=200,
            )
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Aprovar", key=f"ok_{item['id']}"):
                agent.atualizar(item["id"], res, "aprovado_humano")
                st.rerun()
            if b2.button("Salvar correção", key=f"fix_{item['id']}"):
                try:
                    res["dados_extraidos"] = json.loads(editado)
                    agent.atualizar(item["id"], res, "corrigido_humano")
                    st.rerun()
                except json.JSONDecodeError:
                    st.error("JSON inválido.")

# --------------------------- Histórico -------------------------------------
with aba3:
    itens = agent.listar()
    if itens:
        df = pd.DataFrame(
            [
                {
                    "id": i["id"],
                    "data": i["criado_em"],
                    "arquivo": i["arquivo"],
                    "tipo": i["resultado"]["classificacao"]["tipo_documento"],
                    "confiança": i["resultado"]["classificacao"]["score_confianca"],
                    "destino": i["resultado"]["decisao_roteamento"]["destino"],
                    "status": i["status"],
                }
                for i in itens
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("Nenhum documento processado ainda.")
