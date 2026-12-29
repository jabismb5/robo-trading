import copy

import numpy as np
import pandas as pd
import pytest

from robo import armazenamento as arq, binarias, dados, estatistica as est, estrategias, laboratorio, lento, painel, vivo
from robo.config import carregar
from robo.motor import HORA, Motor, rodar
from testes.fonte_falsa import Fonte


@pytest.fixture
def cfg():
    return carregar()


@pytest.fixture
def pasta(tmp_path, monkeypatch):
    monkeypatch.setattr(arq, "PASTA", tmp_path)
    return tmp_path


def sinal(**k):
    return {"entra": True, "sai": False, "stop": 4.0, "alvo": 8.0, "vol": 1.0, "motivo": "m", "motivo_sai": "ms",
            "regime": "lateral", "rsi": 50.0, **k}


def motor(cfg, **k):
    return Motor("X", cfg, HORA, laboratorio=k.pop("laboratorio", False), **k)


T = 1000 * HORA


def test_compra_so_na_abertura_seguinte_e_conta_fecha(cfg):
    m = motor(cfg)
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    assert not m.e["pos"] and m.e["caixa"] == 150
    m.candle(T + HORA, {"BTC": (102, 103, 101, 102)}, {})
    p = m.e["pos"]["BTC"]
    assert p["entrada"] == pytest.approx(102 * 1.0005)
    m.candle(T + 2 * HORA, {"BTC": (102, 115, 101, 112)}, {})
    t = m.trades[0]
    assert t["motivo_saida"] == "alvo atingido" and t["resultado"] > 0
    esperado = t["qtd"] * p["alvo"] * (1 - .0005) * (1 - .002) - t["qtd"] * p["entrada"] * (1 + .002)
    assert t["resultado"] == pytest.approx(esperado)
    assert m.e["caixa"] == pytest.approx(150 + t["resultado"])


def test_stop_perde_no_maximo_o_risco_planejado(cfg):
    m = motor(cfg)
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    m.candle(T + HORA, {"BTC": (100, 101, 99, 100)}, {})
    m.candle(T + 2 * HORA, {"BTC": (100, 120, 90, 100)}, {})  # stop e alvo no mesmo candle
    t = m.trades[0]
    assert t["motivo_saida"] == "stop loss"
    assert t["r"] == pytest.approx(-1, abs=.02) and -t["resultado"] <= 1.51


def test_abertura_abaixo_do_stop_sai_na_abertura(cfg):
    m = motor(cfg)
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    m.candle(T + HORA, {"BTC": (100, 101, 99, 100)}, {})
    m.candle(T + 2 * HORA, {"BTC": (80, 82, 79, 81)}, {})
    assert m.trades[0]["preco_saida"] == pytest.approx(80 * .9995) and m.trades[0]["r"] < -3


def test_nao_aumenta_posicao_depois_de_perder(cfg):
    m = motor(cfg)
    t, valores = T, []
    for _ in range(3):
        m.candle(t, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
        m.candle(t + HORA, {"BTC": (100, 101, 99, 100)}, {})
        valores.append(m.e["pos"]["BTC"]["risco"])
        m.candle(t + 2 * HORA, {"BTC": (100, 100, 90, 95)}, {})
        t += 48 * HORA
        m.e["ultimo_ts"] = t - HORA
    assert valores[0] > valores[1] > valores[2]


def test_travas(cfg):
    def porque(mexe, s=None):
        m = motor(cfg)
        m.candle(T, {"BTC": (100, 101, 99, 100)}, {})
        mexe(m.e)
        m.candle(T + HORA, {"BTC": (100, 101, 99, 100)}, {"BTC": s or sinal()})
        assert not m.e["pend"]
        return m.sinais[-1]["porque"]
    nada = lambda e: None
    assert "suspenso" in porque(lambda e: e.update(suspenso=True))
    assert "pausa" in porque(lambda e: e.update(pausa_ate=T + 9 * HORA))
    assert "perda do dia" in porque(lambda e: e.update(ini_dia=160.0))
    assert "volatilidade" in porque(nada, sinal(vol=5))
    assert "risco" in porque(nada, sinal(stop=float("nan")))
    assert "risco" in porque(nada, sinal(vol=float("nan")))
    assert "custos" in porque(nada, sinal(alvo=1.0))


def test_queda_maxima_suspende(cfg):
    m = motor(cfg)
    m.e["pico"] = 200
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    assert m.e["suspenso"] and not m.e["pend"]


def test_pausa_apos_perdas_seguidas(cfg):
    m = motor(cfg)
    m.e["perdas"] = 3
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    m.candle(T + HORA, {"BTC": (100, 101, 90, 95)}, {})
    assert m.e["pausa_ate"] == T + 25 * HORA


def test_nao_entra_quando_falta_candle_nem_repete(cfg):
    m = motor(cfg)
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    m.candle(T, {"BTC": (100, 101, 99, 100)}, {"BTC": sinal()})
    assert len(m.sinais) == 1
    m.candle(T + 5 * HORA, {"BTC": (100, 101, 99, 100)}, {})
    assert not m.e["pos"]


@pytest.mark.parametrize("rid", "ABC")
def test_estrategia_nao_olha_o_futuro(cfg, rid):
    df = Fonte().candles("BTC", "1h", 0, 1_760_000_000_000).tail(1500).reset_index(drop=True)
    p = cfg["robos"][rid]["parametros"]
    cheio = estrategias.REGRAS[rid](df, p)
    assert cheio.entra.sum() > 0
    pontos = set(range(300, 1500, 97)) | set(np.flatnonzero(cheio.entra)[-8:])
    for n in pontos:
        corte = estrategias.REGRAS[rid](df.iloc[:n + 1], p)
        pd.testing.assert_series_equal(corte.iloc[-1], cheio.iloc[n])


def test_binaria_nao_olha_o_futuro():
    df = Fonte().candles("BTC", "1m", 0, 1_760_000_000_000).tail(800).reset_index(drop=True)
    cheio = binarias.direcoes(df)
    for n in range(200, 800, 37):
        for k, v in binarias.direcoes(df.iloc[:n + 1]).items():
            assert v[-1] == cheio[k][n]


def test_binaria_liquida_certo():
    ts = np.arange(4) * 60_000
    df = pd.DataFrame({"ts": ts, "open": [10, 11, 12, 12], "close": [11, 12, 12, 13]})
    assert binarias.avaliar(df, np.array([1, 0, 0, 0]), 2) == [1]    # entra a 11, vence a 12
    assert binarias.avaliar(df, np.array([-1, 0, 0, 0]), 2) == [0]
    assert binarias.avaliar(df, np.array([0, 1, 0, 0]), 1) == [0]    # empate = perda
    assert binarias.equilibrio(.85) == pytest.approx(.5405, abs=1e-4)


def test_dados_ruins_sao_recusados():
    d = pd.DataFrame({"ts": [1], "open": [10.], "high": [9.], "low": [8.], "close": [10.], "volume": [1.]})
    with pytest.raises(dados.DadosRuins):
        dados.validar(d, "X")


def test_atraso_do_github_da_o_mesmo_resultado(cfg, tmp_path, monkeypatch):
    """Rodar de hora em hora ou recuperar 20 dias de uma vez tem de gerar as mesmas operações."""
    saidas = []
    for passo in (7, 480):
        f = Fonte()
        monkeypatch.setattr(arq, "PASTA", tmp_path / str(passo))
        for h in range(0, 481, passo) if passo == 480 else list(range(0, 480, passo)) + [480]:
            f.agora = 1_760_000_000_000 + h * HORA
            vivo.rodada(cfg, f)
        saidas.append((arq.ler_csv("operacoes.csv"), {k: v["patrimonio"] for k, v in arq.ler_json("estado.json")["robos"].items()}))
    assert len(saidas[0][0]) > 5
    assert [o["id"] for o in saidas[0][0]] and {o["id"] for o in saidas[0][0]} == {o["id"] for o in saidas[1][0]}
    for r in "ABC":
        assert saidas[0][1][r] == pytest.approx(saidas[1][1][r], rel=1e-4)


def test_fonte_fora_do_ar_nao_avanca_e_depois_recupera(cfg, pasta):
    f = Fonte()
    vivo.rodada(cfg, f)
    antes = arq.ler_json("estado.json")["robos"]
    f.fora, f.agora = {"ETHBRL"}, f.agora + 5 * HORA
    _, avisos = vivo.rodada(cfg, f)
    assert avisos and arq.ler_json("estado.json")["robos"] == antes
    f.fora = set()
    vivo.rodada(cfg, f)
    assert arq.ler_json("estado.json")["robos"]["A"]["ultimo_ts"] == antes["A"]["ultimo_ts"] + 5 * HORA


def test_observador_nao_opera(cfg, pasta):
    cfg["modo"] = "observador"
    f = Fonte()
    vivo.rodada(cfg, f)
    f.agora += 480 * HORA
    vivo.rodada(cfg, f)
    assert arq.ler_csv("sinais.csv") and not arq.ler_csv("operacoes.csv")
    assert all(r["patrimonio"] == 150 for r in arq.ler_json("estado.json")["robos"].values())


def test_laboratorio_e_painel_completos(cfg, pasta):
    cfg["laboratorio"].update(dias_1h=400, dias_15m=60, dias_1m=5, sorteios=5)
    f = Fonte()
    vivo.rodada(cfg, f)
    laboratorio.executar(cfg, f)
    painel.gerar(cfg, pasta)
    lab = arq.ler_json("laboratorio.json")
    assert len(lab["resultados"]) == 6 and len(lab["binarias"]["linhas"]) == 15
    # num mercado sorteado, sem padrão nenhum, nada pode ser aprovado
    assert not any(r["aprovado"] for r in lab["resultados"])
    assert not any(l["viavel_85"] for l in lab["binarias"]["linhas"])


def test_estatistica():
    lo, hi = est.wilson(56, 100)
    assert lo < .5 < hi
    assert est.queda_maxima([100, 120, 90, 130]) == pytest.approx(.25)
    assert est.maior_sequencia([1, 1, 0, 1]) == 2


def test_projeto_nao_tem_como_enviar_ordem_real():
    from robo.config import RAIZ
    codigo = "".join(f.read_text(encoding="utf-8") for f in (RAIZ / "robo").glob("*.py")).lower()
    for proibido in ("requests.post", "api/v3/order", "x-mbx-apikey", "signature", "withdraw"):
        assert proibido not in codigo


def test_lento_nao_olha_o_futuro(cfg):
    d = Fonte().candles("BTCBRL", "1d", 0, 1_760_000_000_000)
    cheio = lento.pesos(d, cfg["lento"])
    for n in range(230, len(d), 61):
        assert lento.pesos(d.iloc[:n + 1], cfg["lento"]).iloc[-1] == pytest.approx(cheio.iloc[n])
    assert cheio.max() <= 1 and cheio.min() >= 0


def test_lento_conta_fecha_e_respeita_minimo(cfg):
    c = lento.Carteira(cfg)
    P = {"BTCBRL": 100.0, "ETHBRL": 50.0}
    c.ajustar(T, P, {"BTCBRL": 1.0, "ETHBRL": 0.1})         # ETH pediria R$ 7,50: abaixo da faixa e do minimo
    assert [o["ativo"] for o in c.ordens] == ["BTCBRL"] and c.ordens[0]["valor"] == pytest.approx(75)
    c.marcar(T, P)
    assert c.e["patrimonio"] == pytest.approx(150 - 75 * .002 - 75 * (1 - 1 / 1.0005))
    c.ajustar(T + 1, P, {"BTCBRL": 0.0, "ETHBRL": 0.0})
    assert not c.e["qtd"] and c.e["caixa"] == pytest.approx(150 - c.e["custos"])


def test_lento_nunca_fica_com_caixa_negativo(cfg):
    ds = {a: Fonte(semente=4, deriva=.02).candles(a, "1d", 0, 1_760_000_000_000) for a in cfg["lento"]["ativos"]}
    c = lento.Carteira(cfg, laboratorio=True)
    for i in range(len(ds["BTCBRL"])):
        c.ajustar(i, {a: float(d.open[i]) for a, d in ds.items()}, {a: 1.0 if (i // 7) % 2 else .3 for a in ds})
        assert c.e["caixa"] > -1e-9
    assert len(c.ordens) > 50


def test_lento_ao_vivo_igual_com_atraso(cfg, tmp_path, monkeypatch):
    fins = []
    for passo in (5, 720):
        f = Fonte()
        monkeypatch.setattr(arq, "PASTA", tmp_path / f"L{passo}")
        for h in sorted({*range(0, 720, passo), 720}):
            f.agora = 1_760_000_000_000 + h * HORA
            vivo.rodada(cfg, f)
        fins.append((arq.ler_json("estado.json")["lento"]["patrimonio"], arq.ler_csv("ordens_lento.csv")))
    assert fins[0][1] and [o["id"] for o in fins[0][1]] == [o["id"] for o in fins[1][1]]
    assert all(int(o["ts"]) % lento.DIA == 0 for o in fins[0][1])      # so negocia na virada do dia
    assert fins[0][0] == pytest.approx(fins[1][0])


def test_lento_suspende_na_queda_maxima(cfg):
    c = lento.Carteira(cfg)
    P = {"BTCBRL": 100.0, "ETHBRL": 50.0}
    c.ajustar(T, P, {"BTCBRL": 1.0, "ETHBRL": 1.0})
    P = {a: x / 2 for a, x in P.items()}
    c.marcar(T, P)
    c.ajustar(T + 1, P, {"BTCBRL": 1.0, "ETHBRL": 1.0})
    assert c.e["suspenso"] and not c.e["qtd"]


def test_atualizar_da_versao_1_preserva_historico(cfg, pasta):
    f = Fonte()
    vivo.rodada(cfg, f)
    e = arq.ler_json("estado.json")
    del e["lento"]
    arq.gravar_json("estado.json", e)
    f.agora += 30 * HORA
    vivo.rodada(cfg, f)
    n = arq.ler_json("estado.json")
    assert n["lento"]["patrimonio"] > 0 and n["inicio"] == e["inicio"] and n["robos"]["A"]["ultimo_ts"] > e["robos"]["A"]["ultimo_ts"]
