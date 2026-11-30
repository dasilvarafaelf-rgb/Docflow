"""DocFlow - pipeline do agente: ingestão -> classificação -> extração -> validação -> roteamento."""
import base64
import io
import json
import os
import re
import sqlite3
from datetime import date, datetime

from groq import BadRequestError, Groq
from dotenv import load_dotenv

load_dotenv()

MODEL = os.getenv("DOCFLOW_MODEL", "qwen/qwen3.8-27b")
LIMITE_CONFIANCA = float(os.getenv("DOCFLOW_LIMITE", "0.85"))
DIAS_URGENCIA = int(os.getenv("DOCFLOW_DIAS_URGENCIA", "5"))
DB_PATH = "docflow.db"

# ---------------------------------------------------------------------------
# Configuração dos tipos de documento
# ---------------------------------------------------------------------------
TIPOS = {
    "Nota Fiscal": {
        "campos": ["emissor", "cnpj", "valor_total", "vencimento"],
        "destino": "Fila_Financeiro",
    },
    "Boleto": {
        "campos": ["beneficiario", "cnpj", "valor_total", "vencimento"],
        "destino": "Fila_Financeiro",
    },
    "Contrato": {
        "campos": ["partes", "objeto", "valor", "data_fim_vigencia"],
        "destino": "Fila_Juridico",
    },
    "Curriculo": {
        "campos": ["nome", "email", "telefone", "cargo_pretendido"],
        "destino": "Fila_RH",
    },
    "Documento de Identificacao": {
        "campos": ["nome", "numero_documento", "data_nascimento"],
        "destino": "Fila_Cadastro",
    },
}
PALAVRAS_URGENCIA = ["urgente", "vence hoje", "último aviso", "ultimo aviso", "notificação", "prazo final"]

SYSTEM = f"""Você é o agente de triagem de documentos do DocFlow.
Para cada documento recebido: (1) classifique o tipo, (2) defina a prioridade,
(3) extraia os campos-chave do tipo escolhido, (4) informe um score de confiança de 0 a 1.

Regras:
- Tipos conhecidos e seus campos: {json.dumps({k: v['campos'] for k, v in TIPOS.items()}, ensure_ascii=False)}.
- Se não encaixar em nenhum, use "Outro" e extraia o que for relevante.
- Nunca invente valores. Campo não encontrado ou ilegível: use null e liste em campos_ausentes.
- Campo que você leu mas tem dúvida: liste em campos_suspeitos.
- Datas em AAAA-MM-DD, valores numéricos como número (1840.50), CNPJ/CPF como aparece no documento.
- Prioridade "Urgente" se houver prazo crítico, vencimento muito próximo ou palavras de urgência.
- score_confianca deve refletir legibilidade, completude e certeza da classificação.
- justificativa: 1 ou 2 frases explicando classificação e confiança."""

TOOL = {
    "name": "registrar_triagem",
    "description": "Registra o resultado estruturado da triagem do documento.",
    "input_schema": {
        "type": "object",
        "properties": {
            "tipo_documento": {"type": "string", "enum": list(TIPOS) + ["Outro"]},
            "prioridade": {"type": "string", "enum": ["Normal", "Urgente"]},
            "score_confianca": {"type": "number", "minimum": 0, "maximum": 1},
            "dados_extraidos": {"type": "object", "description": "Campos-chave extraídos (null se ausente)."},
            "campos_ausentes": {"type": "array", "items": {"type": "string"}},
            "campos_suspeitos": {"type": "array", "items": {"type": "string"}},
            "justificativa": {"type": "string"},
        },
        "required": [
            "tipo_documento", "prioridade", "score_confianca",
            "dados_extraidos", "campos_ausentes", "campos_suspeitos", "justificativa",
        ],
    },
}


# ---------------------------------------------------------------------------
# 1. Ingestão
# ---------------------------------------------------------------------------
def _img(dados: bytes, media: str) -> dict:
    b64 = base64.standard_b64encode(dados).decode()
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{b64}"}}


def _pdf_para_conteudo(dados: bytes) -> list[dict]:
    from pypdf import PdfReader

    texto = "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(dados)).pages).strip()
    if len(texto) >= 100:  # PDF digital
        return [{"type": "text", "text": f"Documento (PDF, texto extraído):\n\n{texto}"}]

    import fitz  # pymupdf: PDF escaneado vira imagem (máx. 3 páginas na Groq)

    doc = fitz.open(stream=dados, filetype="pdf")
    imgs = [_img(p.get_pixmap(matrix=fitz.Matrix(1.5, 1.5)).tobytes("png"), "image/png") for p in list(doc)[:3]]
    return [{"type": "text", "text": "Documento (PDF escaneado). Faça a triagem."}] + imgs


def montar_conteudo(nome: str, dados: bytes | None = None, texto: str | None = None) -> list[dict]:
    """Converte PDF, imagem ou texto no formato da API."""
    if texto:
        return [{"type": "text", "text": f"Documento (texto colado):\n\n{texto}"}]

    ext = nome.lower().rsplit(".", 1)[-1]
    if ext == "pdf":
        return _pdf_para_conteudo(dados)
    elif ext in ("png", "jpg", "jpeg", "webp", "gif"):
        media = {"jpg": "image/jpeg", "jpeg": "image/jpeg"}.get(ext, f"image/{ext}")
        return [{"type": "text", "text": "Faça a triagem deste documento."}, _img(dados, media)]
    elif ext == "txt":
        return [{"type": "text", "text": f"Documento (texto):\n\n{dados.decode('utf-8', errors='ignore')}"}]
    raise ValueError(f"Formato não suportado: .{ext}")


# ---------------------------------------------------------------------------
# 2 e 3. Classificação + extração 
# ---------------------------------------------------------------------------
def analisar(conteudo: list[dict]) -> dict:
    client = Groq()  # lê GROQ_API_KEY do .env
    system = (
        SYSTEM
        + "\n\nResponda APENAS com um objeto JSON válido que siga este schema:\n"
        + json.dumps(TOOL["input_schema"], ensure_ascii=False)
    )
    args = dict(
        model=MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": conteudo}],
        temperature=0,
        max_completion_tokens=2000,
        response_format={"type": "json_object"},
    )
    try:
        resp = client.chat.completions.create(reasoning_format="hidden", **args)
    except BadRequestError:
        resp = client.chat.completions.create(**args)

    texto = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.S)
    r = json.loads(texto[texto.find("{") : texto.rfind("}") + 1])
    # sem tool use o formato não é garantido, então preenchemos o que faltar
    r.setdefault("tipo_documento", "Outro")
    r.setdefault("prioridade", "Normal")
    r["score_confianca"] = float(r.get("score_confianca") or 0)
    for k in ("campos_ausentes", "campos_suspeitos"):
        r.setdefault(k, [])
    r.setdefault("dados_extraidos", {})
    r.setdefault("justificativa", "")
    return r


# ---------------------------------------------------------------------------
# 4. Validação (regras determinísticas por cima do que o modelo disse)
# ---------------------------------------------------------------------------
def cnpj_valido(valor: str) -> bool:
    n = re.sub(r"\D", "", valor or "")
    if len(n) != 14 or n == n[0] * 14:
        return False

    def dv(base, pesos):
        r = sum(int(a) * b for a, b in zip(base, pesos)) % 11
        return "0" if r < 2 else str(11 - r)

    p1 = [5, 4, 3, 2, 9, 8, 7, 6, 5, 4, 3, 2]
    p2 = [6] + p1
    return n[12] == dv(n[:12], p1) and n[13] == dv(n[:13], p2)


def _parse_data(v) -> date | None:
    try:
        return datetime.strptime(str(v), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def validar(r: dict) -> dict:
    """Confere campos obrigatórios, CNPJ e datas. Rebaixa o score se achar problemas."""
    dados = r.get("dados_extraidos", {}) or {}
    alertas = []
    tipo = TIPOS.get(r["tipo_documento"])

    if tipo:
        faltando = [c for c in tipo["campos"] if dados.get(c) in (None, "")]
        r["campos_ausentes"] = sorted(set(r.get("campos_ausentes", [])) | set(faltando))

    if dados.get("cnpj") and not cnpj_valido(dados["cnpj"]):
        alertas.append("CNPJ com dígitos verificadores inválidos")
        r["campos_suspeitos"] = sorted(set(r.get("campos_suspeitos", [])) | {"cnpj"})

    for campo in ("vencimento", "data_fim_vigencia"):
        if dados.get(campo) and not _parse_data(dados[campo]):
            alertas.append(f"Data inválida em '{campo}'")

    penalidade = 0.15 * len(r["campos_ausentes"]) + 0.10 * len(alertas)
    r["score_confianca"] = round(max(0.0, r["score_confianca"] - penalidade), 2)
    r["alertas_validacao"] = alertas
    return r


# ---------------------------------------------------------------------------
# 5. Roteamento
# ---------------------------------------------------------------------------
def _eh_urgente(r: dict, texto_bruto: str = "") -> bool:
    if r["prioridade"] == "Urgente":
        return True
    dados = r.get("dados_extraidos", {}) or {}
    for campo in ("vencimento", "data_fim_vigencia"):
        d = _parse_data(dados.get(campo))
        if d and (d - date.today()).days <= DIAS_URGENCIA:
            return True
    return any(p in texto_bruto.lower() for p in PALAVRAS_URGENCIA)


def rotear(r: dict, texto_bruto: str = "") -> dict:
    urgente = _eh_urgente(r, texto_bruto)
    motivos = []
    if r["score_confianca"] < LIMITE_CONFIANCA:
        motivos.append(f"Confiança {r['score_confianca']} abaixo do limite {LIMITE_CONFIANCA}")
    if r["campos_ausentes"]:
        motivos.append("Campos ausentes: " + ", ".join(r["campos_ausentes"]))
    if r["campos_suspeitos"]:
        motivos.append("Campos suspeitos: " + ", ".join(r["campos_suspeitos"]))
    if r["tipo_documento"] == "Outro":
        motivos.append("Tipo de documento não reconhecido")
    motivos += r.get("alertas_validacao", [])

    tipo = TIPOS.get(r["tipo_documento"])
    if urgente:
        destino = "Fila_Prioritaria"
    elif motivos or not tipo:
        destino = "Fila_Auditoria"
    else:
        destino = tipo["destino"]

    return {
        "destino": destino,
        "requer_auditoria_humana": bool(motivos),
        "alerta_urgencia": urgente,
        "motivos_auditoria": motivos,
    }


# ---------------------------------------------------------------------------
# Pipeline completo
# ---------------------------------------------------------------------------
def processar(nome: str, dados: bytes | None = None, texto: str | None = None) -> dict:
    conteudo = montar_conteudo(nome, dados, texto)
    bruto = analisar(conteudo)
    validado = validar(bruto)
    roteamento = rotear(validado, texto or "")
    return {
        "classificacao": {
            "tipo_documento": validado["tipo_documento"],
            "prioridade": "Urgente" if roteamento["alerta_urgencia"] else validado["prioridade"],
            "score_confianca": validado["score_confianca"],
            "justificativa": validado["justificativa"],
        },
        "dados_extraidos": validado["dados_extraidos"],
        "decisao_roteamento": roteamento,
    }


# ---------------------------------------------------------------------------
# Histórico / fila de auditoria (SQLite)
# ---------------------------------------------------------------------------
def _db():
    con = sqlite3.connect(DB_PATH)
    con.execute(
        """CREATE TABLE IF NOT EXISTS historico (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            criado_em TEXT, arquivo TEXT, resultado TEXT, status TEXT)"""
    )
    return con


def salvar(arquivo: str, resultado: dict) -> int:
    status = "pendente_auditoria" if resultado["decisao_roteamento"]["requer_auditoria_humana"] else "aprovado_auto"
    with _db() as con:
        cur = con.execute(
            "INSERT INTO historico (criado_em, arquivo, resultado, status) VALUES (?,?,?,?)",
            (datetime.now().isoformat(timespec="seconds"), arquivo, json.dumps(resultado, ensure_ascii=False), status),
        )
        return cur.lastrowid


def listar(status: str | None = None) -> list[dict]:
    q = "SELECT id, criado_em, arquivo, resultado, status FROM historico"
    args = ()
    if status:
        q += " WHERE status = ?"
        args = (status,)
    with _db() as con:
        rows = con.execute(q + " ORDER BY id DESC", args).fetchall()
    return [
        {"id": i, "criado_em": c, "arquivo": a, "resultado": json.loads(r), "status": s}
        for i, c, a, r, s in rows
    ]


def atualizar(id_: int, resultado: dict, status: str):
    with _db() as con:
        con.execute(
            "UPDATE historico SET resultado=?, status=? WHERE id=?",
            (json.dumps(resultado, ensure_ascii=False), status, id_),
        )
