import streamlit as st
import joblib
import pandas as pd
import numpy as np
from PIL import Image

# 1. CONFIGURAÇÃO DA PÁGINA E IDENTIDADE VISUAL
st.set_page_config(page_title="World Cup 2026 Simulator", layout="wide", page_icon="🏆")

# Exibição do Logo na Barra Lateral
with st.sidebar:
    try:
        logo = Image.open('OIP.webp')
        st.image(logo, use_container_width=True)
    except:
        st.warning("Arquivo OIP.webp não encontrado.")

    st.write("---")
    st.header("⚙️ Painel de Controle")
    if st.button("Reiniciar Simulação"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()


# 2. FUNÇÕES DE SUPORTE (BANDEIRAS E EXIBIÇÃO)
def get_flag(country):
    mapping = {
        "Mexico": "mx", "South Africa": "za", "South Korea": "kr", "Czech Republic": "cz",
        "Canada": "ca", "Bosnia and Herzegovina": "ba", "Qatar": "qa", "Switzerland": "ch",
        "Brazil": "br", "Morocco": "ma", "Haiti": "ht", "Scotland": "gb-sct",
        "United States": "us", "Paraguay": "py", "Australia": "au", "Turkey": "tr",
        "Germany": "de", "Curacao": "cw", "Ivory Coast": "ci", "Ecuador": "ec",
        "Netherlands": "nl", "Japan": "jp", "Sweden": "se", "Tunisia": "tn",
        "Belgium": "be", "Egypt": "eg", "Iran": "ir", "New Zealand": "nz",
        "Spain": "es", "Cape Verde": "cv", "Saudi Arabia": "sa", "Uruguay": "uy",
        "France": "fr", "Senegal": "sn", "Iraq": "iq", "Norway": "no",
        "Argentina": "ar", "Algeria": "dz", "Austria": "at", "Jordan": "jo",
        "Portugal": "pt", "DR Congo": "cd", "Uzbekistan": "uz", "Colombia": "co",
        "England": "gb-eng", "Croatia": "hr", "Ghana": "gh", "Panama": "pa"
    }
    code = mapping.get(country, "un")
    return f"https://flagcdn.com/w80/{code}.png"


def display_match_card(t1, t2, g1, g2):
    """Renderiza um card de confronto estilizado e centralizado."""
    with st.container():
        c1, c_vs, c2 = st.columns([2, 1, 2])

        with c1:
            st.image(get_flag(t1), width=45)
            st.write(f"**{t1}**")

        with c_vs:
            # CORREÇÃO: Parâmetro unsafe_allow_html=True para centralizar o placar
            st.markdown(f"<h2 style='text-align: center; margin: 0;'>{g1} - {g2}</h2>", unsafe_allow_html=True)

        with c2:
            st.image(get_flag(t2), width=45)
            st.write(f"**{t2}**")

        st.write("---")


# 3. CARREGAMENTO DE MODELOS
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('modelo_copa.pkl')
        le = joblib.load('label_encoder.pkl')
        saldo_gols = joblib.load('saldo_gols.pkl')
        return model, le, saldo_gols
    except:
        return None, None, None


model, le, saldo_gols = load_assets()


def simular_com_placar(t1, t2, eliminatorio=False):
    """Simula o jogo com placares realistas usando Poisson ajustado."""
    try:
        # Pegamos o histórico (saldo de gols) de cada time
        h_hist = saldo_gols.get(t1, 0)
        a_hist = saldo_gols.get(t2, 0)

        # 1. Cálculo de Força Relativa
        # Usamos divisor 50 para suavizar a vantagem e evitar placares de 10 gols
        diff_forca = (h_hist - a_hist) / 50

        # 2. Definição da Expectativa de Gols (Lambda)
        # Base de 1.2 gols, ajustada pela força, com teto de 3.0 para realismo
        l1 = max(0.2, min(3.0, 1.2 + diff_forca))
        l2 = max(0.2, min(3.0, 1.2 - diff_forca))

        # 3. Gerar os Gols usando a distribuição de Poisson
        g1 = np.random.poisson(l1)
        g2 = np.random.poisson(l2)

        # 4. Lógica de Desempate (Mata-Mata)
        if eliminatorio and g1 == g2:
            h_id, a_id = le.transform([t1])[0], le.transform([t2])[0]
            input_data = pd.DataFrame([[h_id, a_id, 2026, h_hist, a_hist]],
                                      columns=['home_id', 'away_id', 'year', 'home_history', 'away_history'])

            # Usa o modelo para decidir quem ganha o "gol de desempate"
            probs = model.predict_proba(input_data)[0]
            p_vitoria = [probs[1] / (probs[1] + probs[2]), probs[2] / (probs[1] + probs[2])]
            res = np.random.choice([1, 2], p=p_vitoria)

            if res == 1:
                g1 += 1
            else:
                g2 += 1

        vencedor = t1 if g1 > g2 else t2
        return {"t1": t1, "t2": t2, "g1": g1, "g2": g2, "venc": vencedor}

    except:
        # Fallback caso o modelo falhe
        g1, g2 = np.random.randint(0, 3), np.random.randint(0, 3)
        if eliminatorio and g1 == g2: g1 += 1
        vencedor = t1 if g1 > g2 else t2
        return {"t1": t1, "t2": t2, "g1": g1, "g2": g2, "venc": vencedor}


# 4. CONFIGURAÇÃO DOS GRUPOS
grupos_2026 = {
    'A': ['Mexico', 'South Africa', 'South Korea', 'Czech Republic'],
    'B': ['Canada', 'Bosnia and Herzegovina', 'Qatar', 'Switzerland'],
    'C': ['Brazil', 'Morocco', 'Haiti', 'Scotland'],
    'D': ['United States', 'Paraguay', 'Australia', 'Turkey'],
    'E': ['Germany', 'Curacao', 'Ivory Coast', 'Ecuador'],
    'F': ['Netherlands', 'Japan', 'Sweden', 'Tunisia'],
    'G': ['Belgium', 'Egypt', 'Iran', 'New Zealand'],
    'H': ['Spain', 'Cape Verde', 'Saudi Arabia', 'Uruguay'],
    'I': ['France', 'Senegal', 'Iraq', 'Norway'],
    'J': ['Argentina', 'Algeria', 'Austria', 'Jordan'],
    'K': ['Portugal', 'DR Congo', 'Uzbekistan', 'Colombia'],
    'L': ['England', 'Croatia', 'Ghana', 'Panama']
}

# 5. ESTADO DA SESSÃO
if 'step' not in st.session_state:
    st.session_state.step = 0
    st.session_state.results = {}

st.title("🏆 FIFA World Cup 2026 - AI Analytics Edition")

# --- ETAPA 1: FASE DE GRUPOS ---
if st.session_state.step >= 0:
    st.header("📍 Fase de Grupos")
    if st.session_state.step == 0:
        if st.button("🚀 Simular Grupos"):
            classificados = {}
            todos_3os = []
            for gp, times in grupos_2026.items():
                pts = {t: 0 for t in times}
                for i in range(len(times)):
                    for j in range(i + 1, len(times)):
                        res = simular_com_placar(times[i], times[j])
                        if res['g1'] > res['g2']:
                            pts[times[i]] += 3
                        elif res['g2'] > res['g1']:
                            pts[times[j]] += 3
                        else:
                            pts[times[i]] += 1;
                            pts[times[j]] += 1
                ranking = sorted(pts.items(), key=lambda x: x[1], reverse=True)
                classificados[gp] = [ranking[0][0], ranking[1][0]]
                todos_3os.append({'time': ranking[2][0], 'pts': ranking[2][1]})

            st.session_state.results['grupos'] = classificados
            st.session_state.results['terceiros'] = [t['time'] for t in
                                                     sorted(todos_3os, key=lambda x: x['pts'], reverse=True)[:8]]
            st.session_state.step = 1
            st.rerun()

    if 'grupos' in st.session_state.results:
        cols = st.columns(4)
        for idx, (gp, times) in enumerate(st.session_state.results['grupos'].items()):
            with cols[idx % 4]:
                st.info(f"**Grupo {gp}**")
                st.write(f"1º {times[0]}")
                st.write(f"2º {times[1]}")

# --- ETAPA 2: MATA-MATA COM PLACARES ---
if st.session_state.step >= 1:
    st.write("---")
    st.header("⚔️ Fase Eliminatória")

    if st.session_state.step == 1:
        if st.button("🔥 Iniciar Mata-Mata"):
            c = st.session_state.results['grupos']
            t3 = st.session_state.results['terceiros']

            # 1. Round of 32
            confrontos_r32 = [
                (c['A'][1], c['B'][1]), (c['E'][0], t3[0]), (c['F'][0], c['C'][1]), (c['C'][0], c['F'][1]),
                (c['I'][0], t3[1]), (c['E'][1], c['I'][1]), (c['A'][0], t3[2]), (c['L'][0], t3[3]),
                (c['D'][0], t3[4]), (c['G'][0], t3[5]), (c['K'][1], c['L'][1]), (c['H'][0], c['J'][1]),
                (c['B'][0], t3[6]), (c['J'][0], c['H'][1]), (c['K'][0], t3[7]), (c['D'][1], c['G'][1])
            ]
            r32_res = [simular_com_placar(t1, t2, True) for t1, t2 in confrontos_r32]

            # 2. Oitavas
            v32 = [r['venc'] for r in r32_res]
            oitavas_res = [simular_com_placar(v32[i], v32[i + 1], True) for i in range(0, 16, 2)]

            # 3. Quartas
            v_oit = [r['venc'] for r in oitavas_res]
            quartas_res = [simular_com_placar(v_oit[i], v_oit[i + 1], True) for i in range(0, 8, 2)]

            # 4. Semis e Final
            v_qua = [r['venc'] for r in quartas_res]
            semis_res = [simular_com_placar(v_qua[i], v_qua[i + 1], True) for i in range(0, 4, 2)]
            final_res = simular_com_placar(semis_res[0]['venc'], semis_res[1]['venc'], True)

            st.session_state.results['mata_mata'] = {
                'r32': r32_res, 'oitavas': oitavas_res,
                'quartas': quartas_res, 'semis': semis_res, 'final': final_res
            }
            st.session_state.step = 2
            st.rerun()

    if 'mata_mata' in st.session_state.results:
        mm = st.session_state.results['mata_mata']
        tab1, tab2, tab3, tab4 = st.tabs(["Round of 32", "Oitavas & Quartas", "Semi-Finais", "🏆 GRANDE FINAL"])

        with tab1:
            cols_r32 = st.columns(2)
            for i, jogo in enumerate(mm['r32']):
                with cols_r32[i % 2]: display_match_card(jogo['t1'], jogo['t2'], jogo['g1'], jogo['g2'])

        with tab2:
            col_oit, col_qua = st.columns(2)
            with col_oit:
                st.subheader("Oitavas de Final")
                for jogo in mm['oitavas']: display_match_card(jogo['t1'], jogo['t2'], jogo['g1'], jogo['g2'])
            with col_qua:
                st.subheader("Quartas de Final")
                for jogo in mm['quartas']: display_match_card(jogo['t1'], jogo['t2'], jogo['g1'], jogo['g2'])

        with tab3:
            col_semi1, col_semi2 = st.columns(2)
            with col_semi1:
                display_match_card(mm['semis'][0]['t1'], mm['semis'][0]['t2'], mm['semis'][0]['g1'],
                                   mm['semis'][0]['g2'])
            with col_semi2:
                display_match_card(mm['semis'][1]['t1'], mm['semis'][1]['t2'], mm['semis'][1]['g1'],
                                   mm['semis'][1]['g2'])

        with tab4:
            jf = mm['final']
            st.balloons()
            st.markdown(f"<h1 style='text-align: center; color: #FFD700;'>CAMPEÃO: {jf['venc']}</h1>",
                        unsafe_allow_html=True)

            _, final_col, _ = st.columns([1, 2, 1])
            with final_col:
                display_match_card(jf['t1'], jf['t2'], jf['g1'], jf['g2'])
                st.image(get_flag(jf['venc']), width=200)