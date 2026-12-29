"""Carteira virtual + gestão de risco. O MESMO motor roda no backtest e na simulação ao vivo.

Regras de execução, sempre a favor da prudência:
- o sinal nasce no fechamento de um candle e a compra só ocorre na ABERTURA do seguinte;
- se stop e alvo cabem no mesmo candle, vale o stop;
- se o preço abre abaixo do stop, sai na abertura (pior que o stop);
- toda ordem paga taxa e deslize.
Não existe martingale: o tamanho depende só do patrimônio e da distância do stop."""
from datetime import datetime, timedelta, timezone

BRT = timezone(timedelta(hours=-3))
HORA = 3_600_000


def novo_estado(capital):
    return {"caixa": capital, "pos": {}, "pend": {}, "preco": {}, "pico": capital, "dd_max": 0.0,
            "patrimonio": capital, "dia": "", "ini_dia": capital, "perdas": 0, "pausa_ate": 0,
            "suspenso": False, "ultimo_ts": 0, "bloqueios": {}}


class Motor:
    def __init__(self, robo, cfg, passo_ms, estado=None, perfil=None, versao="", laboratorio=False):
        self.robo, self.passo, self.versao, self.lab = robo, passo_ms, versao, laboratorio
        self.r = cfg["perfis"][perfil or cfg["perfil"]]
        self.c, self.p = cfg["custos"], cfg["protecoes"]
        self.e = estado or novo_estado(cfg["capital"])
        self.observador = cfg["modo"] == "observador" and not laboratorio
        self.trades, self.curva, self.sinais = [], [], []

    @property
    def custo_volta(self):
        return 2 * (self.c["taxa"] + self.c["deslize"])

    def _valor(self):
        return self.e["caixa"] + sum(p["qtd"] * self.e["preco"].get(a, p["entrada"]) for a, p in self.e["pos"].items())

    def _comprar(self, a, ordem, abertura, ts):
        preco = abertura * (1 + self.c["deslize"])
        dist = ordem["stop"]
        base = self._valor()
        por_unidade = dist + preco * self.custo_volta
        valor = min(base * self.r["risco"] / por_unidade * preco, base * self.r["exposicao"],
                    self.e["caixa"] / (1 + self.c["taxa"]))
        if valor < self.c["ordem_minima"]:
            return self._bloqueio(ts, a, "ordem menor que o mínimo")
        qtd = valor / preco
        self.e["caixa"] -= valor * (1 + self.c["taxa"])
        self.e["pos"][a] = {"qtd": qtd, "entrada": preco, "stop": preco - dist, "alvo": preco + ordem["alvo"],
                            "ts": ts, "custo": valor * self.c["taxa"], "base": base, "risco": qtd * por_unidade,
                            "min": preco, "max": preco, "motivo": ordem["motivo"], "regime": ordem["regime"],
                            "rsi": ordem["rsi"]}

    def _vender(self, a, preco_bruto, ts, motivo):
        p = self.e["pos"].pop(a)
        preco = preco_bruto * (1 - self.c["deslize"])
        bruto = p["qtd"] * preco
        taxa = bruto * self.c["taxa"]
        self.e["caixa"] += bruto - taxa
        res = bruto - taxa - p["qtd"] * p["entrada"] - p["custo"]
        self.e["perdas"] = self.e["perdas"] + 1 if res <= 0 else 0
        if self.e["perdas"] >= self.p["perdas_seguidas"]:
            self.e["pausa_ate"] = ts + int(self.p["pausa_horas"] * HORA)
            self.e["perdas"] = 0
        obs = ""
        if res <= 0:
            melhor = (p["max"] - p["entrada"]) / (p["entrada"] - p["stop"])
            sem_custo = p["qtd"] * (preco_bruto - p["entrada"] / (1 + self.c["deslize"]))
            obs = ("custos comeram o ganho" if sem_custo > 0 else
                   "chegou a ganhar 1x o risco e devolveu" if melhor >= 1 else
                   "nunca andou a favor" if melhor < 0.25 else "perda normal da estratégia")
        self.trades.append({
            "id": f"{self.robo}-{a}-{p['ts']}", "robo": self.robo, "ativo": a, "entrada_ts": p["ts"], "saida_ts": ts,
            "preco_entrada": p["entrada"], "preco_saida": preco, "qtd": p["qtd"], "resultado": res,
            "r": res / p["risco"], "retorno": res / p["base"], "custos": p["custo"] + taxa, "regime": p["regime"],
            "rsi": p["rsi"], "motivo_entrada": p["motivo"], "motivo_saida": motivo, "observacao": obs,
            "versao": self.versao})

    def _bloqueio(self, ts, a, porque):
        self.e["bloqueios"][porque] = self.e["bloqueios"].get(porque, 0) + 1
        self.sinais.append({"ts": ts, "robo": self.robo, "ativo": a, "decisao": "NÃO OPEROU", "porque": porque})

    def _barreira(self, ts, a, s, fechamento):
        """Devolve o motivo para NÃO operar, ou None."""
        e = self.e
        if a in e["pos"]:
            return "já está posicionado"
        if e["suspenso"]:
            return "suspenso por queda máxima"
        if ts < e["pausa_ate"]:
            return "pausa após perdas seguidas"
        if e["patrimonio"] <= e["ini_dia"] * (1 - self.r["perda_dia"]):
            return "limite de perda do dia"
        if len(e["pos"]) + len(e["pend"]) >= self.r["max_posicoes"]:
            return "limite de posições"
        if not (s["stop"] > 0 and s["vol"] > 0):
            return "risco não pôde ser calculado"
        if s["vol"] > self.p["volatilidade_max"]:
            return "volatilidade excessiva"
        if s["alvo"] / fechamento < self.p["alvo_sobre_custo"] * self.custo_volta:
            return "alvo pequeno demais para os custos"
        return None

    def candle(self, ts, precos, sinais):
        """precos: {ativo: (abre, max, min, fecha)}; sinais: {ativo: dict com entra/sai...}."""
        e = self.e
        if ts <= e["ultimo_ts"]:
            return  # nunca processa o mesmo candle duas vezes
        contiguo = ts - e["ultimo_ts"] == self.passo
        dia = (ts // 1000 - 10800) // 86400
        if dia != e["dia"]:
            e["dia"], e["ini_dia"] = dia, e["patrimonio"]
        # 1) ordens decididas no candle anterior, executadas na abertura
        pend, e["pend"] = e["pend"], {}
        for a, ordem in pend.items():
            if ordem["tipo"] == "sai":
                if a not in e["pos"]:
                    continue
                if a in precos:
                    self._vender(a, precos[a][0], ts, ordem["motivo"])
                else:
                    e["pend"][a] = ordem
            elif a in precos and contiguo:
                self._comprar(a, ordem, precos[a][0], ts)
            else:
                self._bloqueio(ts, a, "faltaram dados na hora de entrar")
        # 2) stop e alvo dentro do candle
        for a, (ab, mx, mn, fe) in precos.items():
            p = e["pos"].get(a)
            if p:
                if ab <= p["stop"] or mn <= p["stop"]:
                    p["min"] = min(p["min"], mn)
                    self._vender(a, min(ab, p["stop"]), ts, "stop loss")
                elif mx >= p["alvo"]:
                    p["max"] = mx
                    self._vender(a, max(ab, p["alvo"]), ts, "alvo atingido")
                else:
                    p["max"], p["min"] = max(p["max"], mx), min(p["min"], mn)
            e["preco"][a] = fe
        # 3) marca o patrimônio e confere os limites
        v = e["patrimonio"] = self._valor()
        e["pico"] = max(e["pico"], v)
        dd = 1 - v / e["pico"]
        e["dd_max"] = max(e["dd_max"], dd)
        if dd >= self.r["drawdown"] and not self.lab:
            e["suspenso"] = True
        self.curva.append((ts, v))
        # 4) sinais deste fechamento viram ordens para a próxima abertura
        for a, s in sinais.items():
            if a not in precos:
                continue
            if a in e["pos"] and s["sai"] and a not in e["pend"]:
                e["pend"][a] = {"tipo": "sai", "motivo": s["motivo_sai"]}
            elif s["entra"]:
                porque = self._barreira(ts, a, s, precos[a][3])
                if porque:
                    self._bloqueio(ts, a, porque)
                    continue
                self.sinais.append({"ts": ts, "robo": self.robo, "ativo": a, "decisao": "COMPRA", "porque": s["motivo"]})
                if not self.observador:
                    e["pend"][a] = {"tipo": "entra", **{k: s[k] for k in ("stop", "alvo", "motivo", "regime", "rsi")}}
        e["ultimo_ts"] = ts


def rodar(motor, quadros, desde=0):
    """quadros: {ativo: (df_precos, df_sinais)}. Percorre os candles em ordem de tempo."""
    fluxo = {}
    for a, (df, s) in quadros.items():
        ohlc = zip(df.ts.tolist(), df.open.tolist(), df.high.tolist(), df.low.tolist(), df.close.tolist())
        interessa = (s.entra | s.sai).tolist()
        idx = [i for i, x in enumerate(interessa) if x]
        regs = dict(zip(idx, s.iloc[idx].to_dict("records")))
        for i, (ts, *p) in enumerate(ohlc):
            if ts > desde:
                item = fluxo.setdefault(ts, ({}, {}))
                item[0][a] = tuple(p)
                if i in regs:
                    item[1][a] = regs[i]
    for ts in sorted(fluxo):
        motor.candle(ts, *fluxo[ts])
    return motor
