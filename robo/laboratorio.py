"""Laboratório: backtest com custos, separação dos dados, walk-forward, sorteio e projeções."""
import copy

import numpy as np

from . import armazenamento as arq
from . import binarias, dados, estatistica as est, estrategias, lento
from .motor import Motor, rodar

DIA = est.DIA


def _simular(rid, cfg, quadros, iv, sinais=None, perfil=None, versao=""):
    m = Motor(rid, cfg, dados.MS[iv], perfil=perfil, versao=versao, laboratorio=True)
    q = {a: (df, sinais[a]) for a, df in quadros.items()}
    return rodar(m, q)


def _sinais(rid, quadros, p):
    return {a: estrategias.REGRAS[rid](df, p) for a, df in quadros.items()}


def _parte(m, a, b):
    """Só operações que nasceram E terminaram no período, para um não contaminar o outro."""
    return est.resumo([t for t in m.trades if a <= t["entrada_ts"] and t["saida_ts"] < b],
                      [c for c in m.curva if a <= c[0] < b])


def _walk_forward(motores, ini, fim, treino=180, teste=60):
    """Escolhe a variação olhando só o passado e mede no período seguinte, repetidas vezes."""
    out, janelas, t = [], [], ini + treino * DIA
    while t + teste * DIA <= fim:
        notas = []
        for i, m in enumerate(motores):
            r = [x["r"] for x in m.trades if x["entrada_ts"] >= t - treino * DIA and x["saida_ts"] < t]
            notas.append((np.mean(r) if len(r) >= 10 else -9, -i))
        melhor = -max(notas)[1]
        novos = [x for x in motores[melhor].trades if t <= x["entrada_ts"] < t + teste * DIA]
        out += novos
        janelas.append(float(sum(x["r"] for x in novos)))
        t += teste * DIA
    s = est.resumo(out)
    s["janelas"], s["janelas_positivas"] = len(janelas), sum(j > 0 for j in janelas)
    return s


def _aleatorias(rid, cfg, quadros, iv, sinais, alvo, n):
    """Mesmas saídas, mesmo risco, mesma frequência de entradas, mas entradas sorteadas."""
    medias = []
    for k in range(n):
        rng = np.random.default_rng(1000 + k)
        falso = {}
        for a, s in sinais.items():
            s2 = s.copy()
            validos = np.flatnonzero(s.vol.notna().to_numpy())
            e = np.zeros(len(s), bool)
            q = min(int(s.entra.sum()), len(validos))
            e[rng.choice(validos, q, replace=False)] = True
            s2["entra"] = e
            falso[a] = s2
        r = [t["r"] for t in _simular(rid, cfg, quadros, iv, falso).trades]
        if r:
            medias.append(np.mean(r))
    if not medias or alvo is None:
        return None
    return {"media": float(np.mean(medias)),
            "p": float((1 + sum(m >= alvo for m in medias)) / (1 + len(medias))), "sorteios": len(medias)}


def avaliar(rid, cfg, quadros, iv):
    p0 = cfg["robos"][rid]["parametros"]
    ini = max(int(d.ts.iloc[0]) for d in quadros.values())
    fim = max(int(d.ts.iloc[-1]) for d in quadros.values())
    c1, c2 = ini + int((fim - ini) * .6), ini + int((fim - ini) * .8)
    variacoes, motores, sin0 = [], [], None
    for dif in estrategias.GRADE[rid]:
        p = {**p0, **dif}
        s = _sinais(rid, quadros, p)
        sin0 = sin0 or s
        m = _simular(rid, cfg, quadros, iv, s, versao=estrategias.versao(rid, p))
        motores.append(m)
        variacoes.append({"mudanca": dif, "dev": _parte(m, ini, c1), "val": _parte(m, c1, c2)})
    m0 = motores[0]
    tudo = est.resumo(m0.trades, m0.curva)
    r = {"robo": rid, "nome": cfg["robos"][rid]["nome"], "intervalo": iv, "de": ini, "ate": fim,
         "tudo": tudo, "dev": variacoes[0]["dev"], "val": variacoes[0]["val"], "teste": _parte(m0, c2, fim + 1),
         "variacoes": variacoes, "wf": _walk_forward(motores, ini, fim)}
    caro = copy.deepcopy(cfg)
    caro["custos"]["taxa"] *= 2
    caro["custos"]["deslize"] *= 2
    r["custo_dobrado"] = est.resumo(_simular(rid, caro, quadros, iv, sin0).trades)
    r["sorteio"] = _aleatorias(rid, cfg, quadros, iv, sin0, tudo.get("expectativa"), cfg["laboratorio"]["sorteios"])
    r["por_ativo"] = {a: est.resumo([t for t in m0.trades if t["ativo"] == a]) for a in quadros}
    r["por_regime"] = {g: est.resumo([t for t in m0.trades if t["regime"] == g])
                       for g in sorted({t["regime"] for t in m0.trades})}
    r["criterios"] = criterios(r, cfg)
    r["aprovado"] = all(c["ok"] for c in r["criterios"])
    dias = (fim - ini) / DIA
    risco = cfg["perfis"][cfg["perfil"]]["risco"]
    ret = [t["retorno"] for t in m0.trades]
    r["projecoes"] = {pf: {str(d): est.projecao(ret, len(ret) / dias, cfg["capital"], pc["risco"] / risco, d)
                           for d in (30, 90, 180, 365)} for pf, pc in cfg["perfis"].items()}
    passo = max(1, len(m0.curva) // 150)
    r["curva"] = [[t, round(v, 2)] for t, v in m0.curva[::passo]]
    return r


def criterios(r, cfg):
    lim = cfg["perfis"][cfg["perfil"]]["drawdown"]
    pos = lambda s: s.get("expectativa", -1) > 0
    ic = r["teste"].get("ic")
    lista = [
        ("Pelo menos 100 operações no total", r["tudo"]["n"] >= 100),
        ("Pelo menos 30 operações no período de teste", r["teste"]["n"] >= 30),
        ("Lucro nos três períodos separados", all(pos(r[k]) for k in ("dev", "val", "teste"))),
        ("No teste, até o pior lado da margem de erro é positivo", bool(ic and ic[0] > 0)),
        ("Lucro bruto 20% maior que as perdas", (r["tudo"].get("pf") or 0) > 1.2),
        (f"Queda máxima abaixo de {lim:.0%}", r["tudo"].get("queda", 1) < lim),
        ("Walk-forward positivo", pos(r["wf"])),
        ("Continua positivo com o dobro dos custos", pos(r["custo_dobrado"])),
        ("Melhor que 95% das entradas sorteadas", bool(r["sorteio"] and r["sorteio"]["p"] <= 0.05)),
    ]
    return [{"nome": n, "ok": bool(ok)} for n, ok in lista]


def executar(cfg, fonte=dados):
    agora, lab, avisos = fonte.agora_ms(), cfg["laboratorio"], []
    res, hold = [], {}
    for iv, dias in (("1h", lab["dias_1h"]), ("15m", lab["dias_15m"])):
        quadros = {}
        for a in cfg["ativos"]:
            try:
                quadros[a] = fonte.candles(a, iv, agora - dias * DIA, agora)
                n = dados.buracos(quadros[a], iv)
                if n:
                    avisos.append(f"{a} {iv}: {n} buraco(s) no histórico")
            except dados.DadosRuins as e:
                avisos.append(str(e))
        if not quadros:
            continue
        custo = 1 - cfg["custos"]["taxa"] - cfg["custos"]["deslize"]
        hold[iv] = {"retorno": float(np.mean([d.close.iloc[-1] / d.open.iloc[0] for d in quadros.values()]) * custo ** 2 - 1),
                    "queda": float(np.mean([est.queda_maxima(d.close) for d in quadros.values()]))}
        for rid in cfg["robos"]:
            print(f"Laboratório: robô {rid} em {iv}", flush=True)
            res.append(avaliar(rid, cfg, quadros, iv))
    if not res:
        raise dados.DadosRuins("Laboratório sem dados: " + "; ".join(avisos))
    # Ranking pelo desempenho FORA da amostra (pior lado da margem de erro), nunca pelo lucro acumulado.
    nota = lambda r: (r["aprovado"], (r["teste"].get("ic") or [-9])[0])
    res.sort(key=nota, reverse=True)
    principal = lento.laboratorio(cfg, fonte, agora, avisos)
    arq.gravar_json("laboratorio.json", {"feito_em": agora, "lento": principal, "resultados": res, "hold": hold,
                                         "binarias": binarias.executar(cfg, fonte, agora, avisos), "avisos": avisos})
