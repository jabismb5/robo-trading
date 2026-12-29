"""Robô principal: tendência lenta em Bitcoin e Ethereum.

Regra: no fechamento do dia, conta quantas das 4 médias estão abaixo do preço (0 a 4 votos) e investe
essa fração da parte do ativo, reduzida quando o mercado está agitado. Executa na abertura do dia seguinte.
Só compra, sem alavancagem. A mesma carteira roda no laboratório e na simulação ao vivo."""
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

from . import armazenamento as arq, dados, estatistica as est

DIA, HORA = 86_400_000, 3_600_000
ms = lambda s: int(pd.Timestamp(s, tz="UTC").timestamp() * 1000)
PERIODOS = {"ajuste": ("2017-08-01", "2022-01-01"), "validacao": ("2022-01-01", "2024-07-01"),
            "prova": ("2024-07-01", "2100-01-01"), "tudo": ("2017-08-01", "2100-01-01")}


def votos(d, p):
    m = [d.close.rolling(n).mean() for n in p["medias"]]
    return sum((d.close > x).astype(int) for x in m).where(m[-1].notna() & (len(d) >= max(p["medias"])))


def pesos(d, p):
    """Fração (0 a 1) da parte do ativo que deve ficar investida. Usa só dias já fechados."""
    vol = d.close.pct_change().rolling(30).std() * 365 ** .5
    return votos(d, p) / len(p["medias"]) * (p["volatilidade_alvo"] / vol).clip(upper=1)


def versao(p):
    return hashlib.sha256((pathlib.Path(__file__).read_text(encoding="utf-8") + json.dumps(p, sort_keys=True)).encode()).hexdigest()[:8]


class Carteira:
    def __init__(self, cfg, estado=None, laboratorio=False):
        self.p, self.c, self.lab = cfg["lento"], cfg["custos"], laboratorio
        k = cfg["capital"]
        self.e = estado or {"caixa": k, "qtd": {}, "preco": {}, "pico": k, "dd_max": 0.0, "patrimonio": k,
                            "suspenso": False, "ultimo_ts": 0, "custos": 0.0}
        self.ordens, self.curva = [], []

    def _valor(self, precos):
        return self.e["caixa"] + sum(q * precos[a] for a, q in self.e["qtd"].items())

    def ajustar(self, ts, aberturas, alvo, porque=None):
        """alvo: {ativo: 0 a 1}. Vende antes de comprar."""
        e, n = self.e, len(self.p["ativos"])
        v = self._valor(aberturas)
        plano = []
        for a, w in alvo.items():
            atual = e["qtd"].get(a, 0) * aberturas[a]
            w = 0.0 if e["suspenso"] or not np.isfinite(w) else float(w)
            dif = w * v / n - atual
            if atual + dif < 1e-9 and atual > 0 or abs(dif) > self.p["faixa"] * v / n:
                plano.append((dif, a, w))
        for dif, a, w in sorted(plano):
            if dif > 0:
                dif = min(dif, e["caixa"] / (1 + self.c["taxa"]))
            if abs(dif) < self.c["ordem_minima"]:
                continue
            preco = aberturas[a] * (1 + np.sign(dif) * self.c["deslize"])
            # compra: gasta |dif| em moeda; venda: entrega a quantidade que valia |dif| na abertura
            qtd = dif / preco if dif > 0 else dif / aberturas[a]
            taxa = abs(qtd * preco) * self.c["taxa"]
            e["caixa"] -= qtd * preco + taxa
            e["qtd"][a] = e["qtd"].get(a, 0) + qtd
            if e["qtd"][a] * aberturas[a] < 1e-6:
                del e["qtd"][a]
            e["custos"] += taxa + abs(qtd) * abs(preco - aberturas[a])
            self.ordens.append({"id": f"L-{a}-{ts}", "ts": ts, "ativo": a, "lado": "COMPRA" if dif > 0 else "VENDA",
                                "preco": float(preco), "valor": float(abs(qtd * preco)), "taxa": float(taxa), "peso": w,
                                "motivo": "suspenso por queda máxima" if e["suspenso"] else (porque or {}).get(a, "")})

    def marcar(self, ts, precos):
        e = self.e
        e["preco"] = {a: float(x) for a, x in precos.items()}
        v = e["patrimonio"] = float(self._valor(precos))
        e["pico"] = max(e["pico"], v)
        dd = 1 - v / e["pico"]
        e["dd_max"] = max(e["dd_max"], dd)
        if dd >= self.p["queda_maxima"] and not self.lab:
            e["suspenso"] = True
        e["ultimo_ts"] = ts
        self.curva.append((ts, v))


def historico(cfg, diarios):
    """Simula a carteira inteira, com ordem mínima e caixa reais, em candles diários."""
    w = pd.concat({a: pesos(d.set_index("ts"), cfg["lento"]).shift() for a, d in diarios.items()}, axis=1)
    ab, fe = (pd.concat({a: d.set_index("ts")[c] for a, d in diarios.items()}, axis=1) for c in ("open", "close"))
    ok = ab.notna().all(axis=1)
    c = Carteira(cfg, laboratorio=True)
    c.p = {**c.p, "ativos": list(diarios)}
    for ts, x, o, f in zip(ab.index[ok], w[ok].to_dict("records"), ab[ok].to_dict("records"), fe[ok].to_dict("records")):
        c.ajustar(int(ts), o, x)
        c.marcar(int(ts), f)
    return c


def medir(v):
    r = v.pct_change().dropna()
    if len(r) < 60:
        return None
    return {"dias": len(r), "retorno": float(v.iloc[-1] / v.iloc[0] - 1), "ano": float((v.iloc[-1] / v.iloc[0]) ** (365 / len(r)) - 1),
            "queda": est.queda_maxima(v), "sharpe": float(r.mean() / r.std() * 365 ** .5) if r.std() else 0.0}


def _ic_ano(v, n=2000, bloco=20):
    """Margem de 95% do retorno anual, sorteando blocos de 20 dias (mantém as sequências do mercado)."""
    r = np.log(v).diff().dropna().to_numpy()
    if len(r) < 120:
        return None
    rng = np.random.default_rng(5)
    k = len(r) // bloco
    ini = rng.integers(0, len(r) - bloco, (n, k))
    m = np.exp(np.array([np.concatenate([r[i:i + bloco] for i in l]).mean() for l in ini]) * 365) - 1
    return [float(x) for x in np.percentile(m, [2.5, 97.5])]


def _momento(cfg, diarios, real, n=200):
    """Mesmas posições deslocadas no tempo ao acaso. p baixo = acertar o momento fez diferença."""
    w = pd.concat({a: pesos(d.set_index("ts"), cfg["lento"]).shift() for a, d in diarios.items()}, axis=1).fillna(0)
    ab = pd.concat({a: d.set_index("ts").open for a, d in diarios.items()}, axis=1)
    ret = ab.pct_change().shift(-1).fillna(0)
    custo = cfg["custos"]["taxa"] + cfg["custos"]["deslize"]
    def nota(x):
        r = (x * ret.to_numpy()).mean(axis=1) - np.abs(np.diff(x, axis=0, prepend=0)).mean(axis=1) * custo
        return r.mean() / r.std()
    x, rng = w.to_numpy(), np.random.default_rng(9)
    base = nota(x)
    return float((1 + sum(nota(np.roll(x, k, axis=0)) >= base for k in rng.integers(60, len(x) - 60, n))) / (n + 1))


def laboratorio(cfg, fonte, agora, avisos):
    out = {"nome": cfg["lento"]["nome"], "moedas": {}}
    caro = json.loads(json.dumps(cfg))
    caro["custos"]["taxa"] *= 2
    caro["custos"]["deslize"] *= 2
    for moeda in ("USDT", "BRL"):
        ds = {}
        for a in cfg["lento"]["ativos"]:
            par = a.replace("BRL", moeda)
            try:
                ds[par] = fonte.candles(par, "1d", ms("2017-08-01"), agora)
            except dados.DadosRuins as erro:
                avisos.append(f"Tendência Lenta: {erro}")
        if len(ds) < len(cfg["lento"]["ativos"]):
            continue
        c, c2 = historico(cfg, ds), historico(caro, ds)
        v, v2 = (pd.Series(dict(x.curva)) for x in (c, c2))
        h = pd.concat({a: d.set_index("ts").close for a, d in ds.items()}, axis=1).dropna()
        h = (h / h.iloc[0]).mean(axis=1)
        corta = lambda s, k: s[(s.index >= ms(PERIODOS[k][0])) & (s.index < ms(PERIODOS[k][1]))]
        r = {"desde": int(v.index[0]), "ordens": len(c.ordens),
             "periodos": {k: {"robo": medir(corta(v, k)), "segurar": medir(corta(h, k))} for k in PERIODOS},
             "custo_dobrado": medir(v2), "ic_prova": _ic_ano(corta(v, "prova")), "momento": _momento(cfg, ds, None)}
        q = r["periodos"]
        bom = lambda k: bool(q[k]["robo"] and q[k]["robo"]["ano"] > 0)
        r["criterios"] = [{"nome": n, "ok": bool(x)} for n, x in (
            ("Lucro nos três períodos separados", all(bom(k) for k in ("ajuste", "validacao", "prova"))),
            ("Continua positivo com o dobro dos custos", r["custo_dobrado"]["ano"] > 0),
            ("Rendeu mais que comprar e segurar na prova final", bom("prova") and q["prova"]["robo"]["ano"] > q["prova"]["segurar"]["ano"]),
            ("Caiu menos que comprar e segurar", q["tudo"]["robo"]["queda"] < q["tudo"]["segurar"]["queda"]),
            ("Momento das trocas melhor que 95% dos sorteios", r["momento"] <= 0.05),
            ("Na prova final, até o pior lado da margem de erro é positivo", r["ic_prova"] and r["ic_prova"][0] > 0))]
        r["aprovado"] = all(x["ok"] for x in r["criterios"])
        out["moedas"][moeda] = r
    return out


def rodada(cfg, estado, agora, fonte, avisos):
    """Percorre as horas já fechadas. Só decide na primeira hora de cada dia (UTC), que abre às 21h de Brasília."""
    p = cfg["lento"]
    e = estado.get("lento")
    try:
        ini = (e["ultimo_ts"] if e else agora - 3 * HORA) - 2 * HORA
        horas = {a: fonte.candles(a, "1h", ini, agora) for a in p["ativos"]}
        dias = {a: fonte.candles(a, "1d", ini - (max(p["medias"]) + 60) * DIA, agora).set_index("ts") for a in p["ativos"]}
        for a in p["ativos"]:
            if dados.atrasado(horas[a], "1h", agora) or len(dias[a]) < max(p["medias"]) + 5:
                raise dados.DadosRuins(f"{a}: dados atrasados ou insuficientes")
    except dados.DadosRuins as erro:
        avisos.append(f"{p['nome']}: {erro}")
        return [], []
    alvo = {a: pesos(d, p) for a, d in dias.items()}
    voto = {a: votos(d, p) for a, d in dias.items()}
    c = Carteira(cfg, e)
    h = {a: d.set_index("ts") for a, d in horas.items()}
    comuns = sorted(set.intersection(*(set(x.index) for x in h.values())))
    if not e:
        c.e["ultimo_ts"] = comuns[-1] - HORA
        c.e["inicio"] = agora
    c.e.setdefault("hold", {})
    for ts in comuns:
        if ts <= c.e["ultimo_ts"]:
            continue
        ontem = ts // DIA * DIA - DIA
        if c.e.get("dia") != ontem and (ts % DIA == 0 or c.e.get("dia")) and not c.observa(cfg):
            if any(ontem not in alvo[a].index for a in p["ativos"]):
                avisos.append(f"{p['nome']}: falta o fechamento de um dia, posição mantida")
            else:
                c.ajustar(ts, {a: float(h[a].open[ts]) for a in h}, {a: alvo[a][ontem] for a in h},
                          {a: f"{int(voto[a][ontem])} de {len(p['medias'])} médias a favor" for a in h})
            c.e["dia"] = ontem
        if not c.e["hold"]:
            c.e["hold"] = {a: float(h[a].close[ts]) for a in h}
        c.marcar(ts, {a: float(h[a].close[ts]) for a in h})
    c.e["leitura"] = {a: {"votos": int(voto[a].iloc[-1]), "peso": float(alvo[a].iloc[-1])} for a in h}
    c.e["versao"] = versao(p)
    estado["lento"] = c.e
    custo = 1 - cfg["custos"]["taxa"] - cfg["custos"]["deslize"]
    linhas = [{"ts": ts + HORA, "L": round(v, 4), "hold": round(cfg["capital"] * custo * float(np.mean(
        [h[a].close[ts] / x for a, x in c.e["hold"].items()])), 4)} for ts, v in c.curva]
    return c.ordens, linhas


Carteira.observa = lambda self, cfg: cfg["modo"] == "observador"
