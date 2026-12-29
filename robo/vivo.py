"""Rodada do simulador: busca os candles fechados desde a última vez e os processa em ordem.
Se o GitHub atrasar ou falhar, a rodada seguinte recupera tudo, candle por candle."""
import copy

from . import armazenamento as arq
from . import dados, estrategias, lento
from .motor import Motor, novo_estado, rodar

AQUECIMENTO = 600  # candles antes do primeiro decidido, para os indicadores estabilizarem
SALVAR_A_CADA = 6 * 3_600_000


def rodada(cfg, fonte=dados):
    agora = fonte.agora_ms()
    estado = arq.ler_json("estado.json") or {"inicio": agora, "robos": {}, "salvo_em": 0, "hold": {}}
    estado = copy.deepcopy(estado)
    trades, sinais, curvas, avisos, mercado, cache = [], [], {}, [], {}, {}

    ultimos = [r["ultimo_ts"] for r in estado["robos"].values() if r["ultimo_ts"]]
    for rid, rc in cfg["robos"].items():
        iv = rc["intervalo"]
        passo = dados.MS[iv]
        est = estado["robos"].get(rid) or novo_estado(cfg["capital"])
        desde = est["ultimo_ts"]
        inicio = min([desde or agora] + ultimos) - AQUECIMENTO * passo
        quadros = {}
        for a in cfg["ativos"]:
            if (a, iv) not in cache:
                try:
                    df = fonte.candles(a, iv, inicio, agora)
                    if dados.atrasado(df, iv, agora):
                        raise dados.DadosRuins(f"{a}: cotação atrasada")
                    if len(df) < 250:
                        raise dados.DadosRuins(f"{a}: histórico insuficiente")
                    n = dados.buracos(df.tail(300), iv)
                    if n:
                        avisos.append(f"{a}: {n} falha(s) na sequência de candles")
                    cache[a, iv] = df
                except dados.DadosRuins as e:
                    avisos.append(str(e))
                    cache[a, iv] = None
            if cache[a, iv] is not None:
                quadros[a] = (cache[a, iv], estrategias.REGRAS[rid](cache[a, iv], rc["parametros"]))
        if len(quadros) < len(cfg["ativos"]):
            # Dados incompletos: ninguém avança. A próxima rodada recupera este período.
            estado["robos"][rid] = est
            curvas[rid] = []
            continue
        motor = Motor(rid, cfg, passo, est, versao=estrategias.versao(rid, rc["parametros"]))
        if not desde:
            # Estreia: começa do último candle fechado, sem inventar operações no passado.
            est["ultimo_ts"] = desde = int(max(df.ts.iloc[-1] for df, _ in quadros.values())) - passo
        rodar(motor, quadros, desde)
        estado["robos"][rid] = motor.e
        trades += motor.trades
        sinais += motor.sinais
        curvas[rid] = motor.curva
        for a, (df, s) in quadros.items():
            u = s.iloc[-1]
            mercado[a] = {"preco": float(df.close.iloc[-1]), "ts": int(df.ts.iloc[-1] + passo),
                          "regime": u.regime, "rsi": round(float(u.rsi), 1),
                          "var24": float(df.close.iloc[-1] / df.close.iloc[-1 - 86_400_000 // passo] - 1)}

    if mercado and not estado["hold"]:
        estado["hold"] = {a: m["preco"] for a, m in mercado.items()}
    ordens, linhas_l = lento.rodada(cfg, estado, agora, fonte, avisos)
    arq.anexar_csv("ordens_lento.csv", ordens, ["id"])
    arq.anexar_csv("patrimonio_lento.csv", linhas_l, ["ts"])
    linhas = _patrimonio(estado, curvas, cache, cfg)
    if not arq.ler_csv("patrimonio.csv") and linhas:
        linhas = linhas[-1:]
    novas = arq.anexar_csv("operacoes.csv", trades, ["id"])
    arq.anexar_csv("sinais.csv", sinais, ["ts", "robo", "ativo", "decisao"])
    arq.anexar_csv("patrimonio.csv", linhas, ["ts"])
    salvar = bool(novas or sinais or ordens) or agora - estado["salvo_em"] >= SALVAR_A_CADA
    if salvar:
        estado["salvo_em"] = agora
    estado["ultima_rodada"], estado["avisos"], estado["mercado"] = agora, avisos, mercado or estado.get("mercado", {})
    arq.gravar_json("estado.json", estado)
    return salvar, avisos


def _patrimonio(estado, curvas, cache, cfg):
    """Uma linha por hora com o patrimônio de cada robô e o de quem só comprou e segurou."""
    hora = 3_600_000
    ids = list(cfg["robos"])
    mapas = {r: {(ts + dados.MS[cfg["robos"][r]["intervalo"]]) // hora * hora: v for ts, v in curvas.get(r) or []} for r in ids}
    comuns = sorted(set.intersection(*(set(m) for m in mapas.values()))) if ids else []
    precos = {}
    for (a, iv), df in cache.items():
        if df is not None:
            precos[a] = dict(zip(((df.ts + dados.MS[iv]) // hora * hora).tolist(), df.close.tolist()))
    custo = 1 - cfg["custos"]["taxa"] - cfg["custos"]["deslize"]
    linhas = []
    for ts in comuns:
        h = [precos[a][ts] / p for a, p in estado["hold"].items() if ts in precos.get(a, {})]
        if len(h) != len(estado["hold"]):
            continue
        linhas.append({"ts": ts, **{r: round(mapas[r][ts], 4) for r in ids},
                       "hold": round(cfg["capital"] * custo * sum(h) / len(h), 4)})
    return linhas
