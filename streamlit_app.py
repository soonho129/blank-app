# streamlit_app.py
"""
Streamlit 앱: '데이터로 본 폭염의 위험 시간대' 대시보드
- 공식 공개 데이터 대시보드 (기상청(KMA) 관련 데이터 시도)
  출처(예시):
    - 기상청 기후정보포털 / 폭염 통계 차트: https://data.kma.go.kr/climate/heatWave/selectHeatWaveChart.do
    - 기상자료개방포털 '폭염-데이터셋': https://data.kma.go.kr/data/weatherIssue/slthtList.do?pgmNo=690
  (위 URL들을 코드 주석에 명시 — 실제 API/CSV 접근은 공개 API/페이지 구조에 따라 달라집니다.)

- 사용자 입력 대시보드 (프롬프트 내 제공된 '보고서 문서' 텍스트만 사용)
  -> 업로드 요구 없음. 내부적으로 텍스트(사용자 제공)를 파싱하여 시각화(단어 빈도, 지역 언급 등)를 생성합니다.

구현 규칙 요약(코드에 반영):
- 표준화 컬럼: date / value / group(optional)
- 전처리: 결측 처리 / 형변환 / 중복 제거 / 미래 데이터 제거 (로컬 자정 이후 데이터 제거)
- 캐싱: @st.cache_data 사용
- CSV 다운로드 버튼 제공
- 한글 UI
- Pretendard 폰트 적용 시도 (없으면 자동 생략)
"""

import io
import time
from typing import Tuple
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import dateutil.parser
import streamlit as st
import matplotlib.pyplot as plt
import plotly.express as px

st.set_page_config(page_title="폭염 데이터 대시보드 (공개데이터 + 입력데이터)",
                   layout="wide")

# ---------------------------
# Pretendard 폰트 적용 시도
# ---------------------------
# 사용자 환경에 /fonts/Pretendard-Bold.ttf 경로가 존재하면 시도합니다.
# 실패하면 무시.
PRETENDARD_PATH = "/fonts/Pretendard-Bold.ttf"
try:
    with open(PRETENDARD_PATH, "rb"):
        # Matplotlib font 설정 시도
        plt.rcParams['font.family'] = 'Pretendard'
        plt.rcParams['font.sans-serif'] = ['Pretendard']
        # Plotly: set default template font in figures later
        PLOTLY_FONT = "Pretendard"
        font_notice = "Pretendard 폰트를 적용했습니다."
except Exception:
    PLOTLY_FONT = None
    font_notice = "Pretendard 폰트를 찾을 수 없어 기본 폰트를 사용합니다."

st.markdown(f"### 데이터 대시보드 (Streamlit + Codespaces 실행용)")
st.caption(font_notice)

# ---------------------------
# 공통 유틸: 오늘(로컬 자정) 기준
# ---------------------------
@st.cache_data
def today_local_date():
    # 로컬 시스템 시간 기준 "오늘 날짜" (00:00)
    return pd.Timestamp.now().normalize()

TODAY = today_local_date()

# ---------------------------
# 공개 데이터: 기상청 데이터 로드 시도 (재시도 -> 실패 시 예시 데이터)
# ---------------------------
KMA_CSV_URL = "https://data.kma.go.kr/data/weatherIssue/slthtList.do?pgmNo=690"  # (페이지 URL; 실제 CSV 링크가 아닐 수 있음)
# 명시적 출처 주석 (파일 내에 남김)
# 출처: '폭염-데이터셋', 기상자료개방포털, https://data.kma.go.kr/data/weatherIssue/slthtList.do?pgmNo=690
# 추가 출처: 기상청 기후정보포털 / 폭염 통계 차트 - https://data.kma.go.kr/climate/heatWave/selectHeatWaveChart.do

@st.cache_data
def fetch_kma_data(url: str, max_retries: int = 3, backoff_sec: float = 1.0) -> Tuple[pd.DataFrame, bool, str]:
    """
    시도해서 CSV/JSON을 불러오고, 실패하면 (예시 데이터, False, 메시지) 반환.
    반환: (df, success_bool, message)
    - df 컬럼은 표준화: date, value, group(optional)
    """
    session = requests.Session()
    for attempt in range(1, max_retries + 1):
        try:
            # 실제 서비스는 CSV 다운로드 링크 또는 API 엔드포인트 필요.
            # 여기서는 페이지에 직접 GET을 시도하고, CSV 링크가 있다면 파싱할 수 있도록 시도하거나
            # JSON API를 기대합니다. (현실적으로 KMA는 별도 다운로드 링크를 요구할 수 있음)
            resp = session.get(url, timeout=10)
            if resp.status_code == 200:
                text = resp.text
                # 간단한 시도: 만약 CSV 헤더가 포함된 텍스트면 바로 읽기
                if "," in text and "\n" in text and "date" in text.lower():
                    try:
                        df = pd.read_csv(io.StringIO(text))
                        # 표준화 시도
                        if 'date' not in df.columns:
                            # 시도해볼 표준 컬럼 이름들
                            for col in df.columns:
                                if 'date' in col.lower() or '일자' in col:
                                    df = df.rename(columns={col: 'date'})
                                    break
                        # 간단한 정리
                        if 'date' in df.columns:
                            df['date'] = pd.to_datetime(df['date'], errors='coerce')
                            # choose first numeric column as value
                            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
                            if numeric_cols:
                                df = df.rename(columns={numeric_cols[0]: 'value'})
                            else:
                                # fallback: create a value column as 1 (presence)
                                df['value'] = 1
                        else:
                            # fallback structure
                            df = pd.DataFrame({
                                'date': pd.date_range(end=TODAY, periods=10),
                                'value': np.random.randint(0,5, size=10),
                                'group': ['전국']*10
                            })
                        # remove future dates
                        if 'date' in df.columns:
                            df = df[df['date'] <= TODAY]
                        # drop duplicates, na handling
                        df = df.drop_duplicates().reset_index(drop=True)
                        df['value'] = pd.to_numeric(df['value'], errors='coerce').fillna(0)
                        return df, True, "공개 데이터 로드 성공"
                    except Exception:
                        # not a direct CSV - continue to fallback creation
                        pass
                # If not a CSV, break to fallback creation
                break
            else:
                time.sleep(backoff_sec * attempt)
        except Exception:
            time.sleep(backoff_sec * attempt)
    # 실패 시 예시 데이터 반환 (한국어 안내에 사용)
    sample_df = pd.DataFrame({
        'date': pd.date_range(end=TODAY, periods=12, freq='M'),
        'value': [5,6,7,9,12,15,18,14,10,8,6,4],
        'group': ['전국']*12
    })
    # ensure no future dates
    sample_df = sample_df[sample_df['date'] <= TODAY]
    return sample_df, False, "공개 데이터 로드 실패 — 예시 데이터로 대체됨. (기상청 데이터 URL 또는 API 확인 필요)"

# 공개 데이터 로드
with st.expander("① 공식 공개 데이터 (기상청) 소스에서 불러오기"):
    st.write("출처(예시): 기상자료개방포털 '폭염-데이터셋' 및 기후정보포털. (코드 주석 참조)")
    df_kma, success_kma, msg_kma = fetch_kma_data(KMA_CSV_URL)
    if not success_kma:
        st.warning("공개 데이터 로드를 시도했으나 실패했습니다. 예시 데이터로 대체하여 표시합니다.\n원래 데이터 사용을 원하시면 기상청의 직접적인 CSV/JSON 다운로드 URL을 제공해 주세요.")
    st.info(msg_kma)
    st.dataframe(df_kma.head(20), use_container_width=True)

# ---------------------------
# 공개 데이터 대시보드 구성 (한국어 UI)
# ---------------------------
def render_public_dashboard(df: pd.DataFrame):
    st.header("공개 데이터 기반 폭염 현황 (예시/실제 데이터)")
    col1, col2 = st.columns([2,1])
    with col1:
        st.subheader("시간에 따른 폭염 지표")
        if 'date' in df.columns:
            df_ts = df.sort_values('date')
            # 기본적으로 'value'가 존재하도록 보장
            if 'value' not in df_ts.columns:
                df_ts['value'] = 1
            fig = px.line(df_ts, x='date', y='value', title="폭염 지표 추이", labels={'date':'날짜', 'value':'값'})
            if PLOTLY_FONT:
                fig.update_layout(font=dict(family=PLOTLY_FONT))
            st.plotly_chart(fig, use_container_width=True)
            # CSV 다운로드
            csv_buf = df_ts.to_csv(index=False).encode('utf-8')
            st.download_button("전처리된 공개 데이터 CSV 다운로드", csv_buf, file_name="kma_heatwave_processed.csv", mime="text/csv")
        else:
            st.write("공개 데이터에 'date' 컬럼이 없습니다. (원본을 확인하세요.)")
    with col2:
        st.subheader("기본 통계")
        # line 179 (수정됨)
        st.metric("관측 기간 시작", df['date'].min().strftime("%Y-%m-%d") if 'date' in df.columns else "N/A")
        st.metric("관측 기간 종료 (오늘 기준 필터 적용)",df['date'].max().strftime("%Y-%m-%d") if 'date' in df.columns else "N/A")
        st.write("요약 통계")
        st.write(df.describe(include='all'))

render_public_dashboard(df_kma)

# ---------------------------
# 사용자 입력 대시보드: '보고서 텍스트'만 사용 (파일 업로드 X)
# ---------------------------
# 사용자가 프롬프트에 제공한 텍스트(아래)는 코드 내부에서 직접 사용됩니다.
USER_REPORT_TEXT = """
보고서 제목 (가제) : 청소년을 위한 폭염 예방 가이드
서론 (문제 제기)
매년 여름마다 폭염이 점점 더 심해지고 있다. 최근 2025년 여름에는 낮 기온이 35도를 넘는 날이 많아지면서 청소년들도 열사병이나 탈수 같은 온열질환에 쉽게 노출되고 있다. 특히 학교에서는 점심시간이나 체육 활동 등 야외에서 활동할 기회가 많기 때문에 더 위험하다. 하지만 폭염 예방법에 대해 제대로 알고 있는 청소년은 많지 않다. 그래서 우리는 청소년에게 폭염이 어떤 영향을 주는지 살펴보고, 건강을 지키기 위한 올바른 예방법을 알리는 것이 중요하다고 생각해 찾아보고자 한다.

본론 1 (데이터 분석)
폭염은 전국적으로 발생하지만, 지역에 따라 차이가 있다. 기상청 지역별 폭염일수를 보면, 대구,경북과 남부 내륙 지역은 폭염이 집중적으로 나타나 여름철 위험이 높다. 반면, 강원 산간 지역 등은 상대적으로 폭염일수가 적다. 이러한 지역별 폭염 차이는 학생들의 통학 환경이나 체육 활동 등 일상에도 직접적인 영향을 미치므로, 청소년 안전 대책을 마련하기 위해 폭염 현황을 정확히 파악하는 것이 중요하다. 
본론 2 (원인 및 영향 탐구)
폭염이 심해지는 근본적 원인은 지구온난화와 도시열섬현상 때문이다. 온실가스 배출로 지구 평균 기온이 상승하면서 여름철 폭염 발생 일수가 꾸준히 증가하고 있다. 특히 도시는 아스팔트와 콘크리트가 낮 동안 열을 흡수했다가 밤에 방출하면서 주변보다 온도가 더 높게 유지되는 ‘도시 열섬 현상’이 뚜렷하다. 여기에 에어컨 사용 증가로 발생하는 배출 열까지 겹쳐 폭염이 악순환된다.
이러한 폭염은 청소년들의 생활 전반에 영향을 준다. 건강 측면에서는 체온 조절 능력이 약한 청소년들이 열사병, 탈수 같은 온열질환에 더 쉽게 노출된다. 사회적으로는 냉방 비용과 전력 사용량이 늘어나 가정과 학교의 부담이 커지고, 전력 부족 문제로 인해 냉방 유지가 어려워질 수도 있다. 또한 교실 온도가 올라가면 수업 집중력이 떨어져 학습권이 침해되고, 장기적으로 교육 기회의 불평등으로 이어질 수 있다.
뿐만 아니라, 폭염은 청소년의 정서적 안정과 정신 건강에도 영향을 미친다. 더운 날씨로 수면의 질이 떨어지면 피로와 스트레스가 쌓이고, 이는 학업 수행 능력 저하, 감정 조절의 어려움, 우울감으로 이어질 수 있다. 결국 폭염은 단순한 날씨 문제가 아니라, 청소년의 건강·학습·정서를 동시에 위협하는 심각한 사회 문제라 할 수 있다

결론 (제언) 그래서, 우리는 무엇을 해야 할까?
청소년이 폭염을 안전하게 이겨내기 위해서는 무엇보다 예방 행동 수칙 준수가 중요하다.
첫째, 낮 12시~오후 5시에는 야외 활동을 자제한다. 둘째, 물을 자주 마시고, 카페인·탄산음료 대신 물이나 이온음료를 선택한다. 셋째, 가벼운 옷차림과 모자, 양산을 활용한다. 넷째, 열사병 초기 증상(어지럼증, 두통, 근육 경련 등)이 나타나면 즉시 그늘에서 휴식을 취하고 필요하면 의료기관을 찾는다. 또한, 학교와 지역사회 차원에서도 청소년을 위한 폭염 쉼터, 냉방 지원, 안전 교육이 필요하다.

따라서 우리는 “데이터로 본 폭염의 위험 시간대”를 기억하고, 작은 생활 습관 변화로 스스로를 지킬 수 있어야 한다.

참고 자료
https://data.kma.go.kr/climate/heatWave/selectHeatWaveChart.do
‘폭염-데이터셋, 기상자료개방포털, https://data.kma.go.kr/data/weatherIssue/slthtList.do?pgmNo=690‘
"""

@st.cache_data
def parse_text_to_table(text: str) -> pd.DataFrame:
    """
    사용자 제공 텍스트(보고서)를 파싱하여 '단어 빈도'와 '지역 언급' 테이블 생성
    표준화 컬럼: date (선택적), value, group(optional)
    - 이 데이터는 '문서 기반 메타데이터' 형태이며, 사용자의 텍스트만으로 생성됨.
    """
    import re
    # 간단한 전처리: 문장 나누기, 소문자화, 특수문자 제거
    cleaned = re.sub(r"[^\w\s\-가-힣]", " ", text)
    tokens = cleaned.split()
    # 불용어(한국어 최소)
    stopwords = set(["이", "가", "은", "는", "하다", "있다", "것", "수", "및", "또한", "의", "로", "다", "에", "등", "그", "이번", "최근"])
    words = [w for w in tokens if len(w) > 1 and w.lower() not in stopwords]
    # 단어 빈도
    from collections import Counter
    ctr = Counter(words)
    top = ctr.most_common(40)
    df_words = pd.DataFrame(top, columns=['word','count'])
    # 지역 언급 추출(간단히 키워드 매칭)
    regions = ['대구','경북','강원','남부','내륙','강원 산간','전국','서울','부산','대전','광주']
    region_counts = []
    for r in regions:
        c = text.count(r)
        if c>0:
            region_counts.append({'region': r, 'mentions': c})
    if not region_counts:
        region_counts = [{'region':'언급없음','mentions':0}]
    df_regions = pd.DataFrame(region_counts)
    # 표준화: 만들어진 df_words를 날짜 없는 표로 변환 (date optional)
    df_words_std = df_words.rename(columns={'count':'value'}).assign(date=pd.NaT)
    df_words_std = df_words_std[['date','value','word']].rename(columns={'word':'group'})
    # regions as another table (convert to standard columns)
    df_regions_std = df_regions.rename(columns={'mentions':'value','region':'group'}).assign(date=pd.NaT)
    return df_words_std, df_regions_std

df_words_std, df_regions_std = parse_text_to_table(USER_REPORT_TEXT)

# 사용자 대시보드 렌더링
st.header("② 사용자 제공 텍스트 기반 대시보드 (입력 데이터: 보고서 텍스트만 사용)")
st.write("앱 실행 중 별도 파일 업로드를 요구하지 않습니다. 아래 시각화는 제출하신 보고서 텍스트 내용만으로 생성했습니다.")

col1, col2 = st.columns([2,1])
with col1:
    st.subheader("문서 내 단어 빈도 (상위)")
    # 시각화: 상위 20
    display_words = df_words_std.sort_values('value', ascending=False).head(20)
    if not display_words.empty:
        fig = px.bar(display_words, x='group', y='value', labels={'group':'단어', 'value':'빈도'}, title="보고서 주요 단어 빈도")
        if PLOTLY_FONT:
            fig.update_layout(font=dict(family=PLOTLY_FONT))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("시각화할 단어 데이터가 없습니다.")
    # CSV 다운로드 for words
    csv_buf_words = display_words.to_csv(index=False).encode('utf-8')
    st.download_button("단어 빈도 데이터 CSV 다운로드", csv_buf_words, file_name="user_report_wordfreq.csv", mime="text/csv")
with col2:
    st.subheader("지역 언급 요약")
    st.table(df_regions_std[['group','value']].rename(columns={'group':'지역','value':'언급수'}))
    csv_buf_regions = df_regions_std.to_csv(index=False).encode('utf-8')
    st.download_button("지역 언급 데이터 CSV 다운로드", csv_buf_regions, file_name="user_report_regions.csv", mime="text/csv")

# ---------------------------
# 사용자 데이터 맞춤 사이드바 옵션 자동 구성
# (텍스트 데이터이므로 시간 필터는 비활성화, 단어 상위 N 설정 제공)
# ---------------------------
st.sidebar.header("사용자 대시보드 옵션")
top_n = st.sidebar.slider("단어 상위 갯수", min_value=5, max_value=40, value=20)
show_regions_map = st.sidebar.checkbox("지역 시각화(간단)", value=False)

# 반영한 시각화 업데이트
display_words2 = df_words_std.sort_values('value', ascending=False).head(top_n)
fig2 = px.bar(display_words2, x='group', y='value', labels={'group':'단어', 'value':'빈도'}, title=f"상위 {top_n}개 단어")
if PLOTLY_FONT:
    fig2.update_layout(font=dict(family=PLOTLY_FONT))
st.plotly_chart(fig2, use_container_width=True)

# 지역 시각화 (간단): 단, 좌표를 생성하지 않고 크기 차이로 표시
if show_regions_map:
    st.subheader("지역 언급 비주얼 (간단)")
    # 좌표 정보가 없으므로 막대/도넛으로 대체
    fig3 = px.pie(df_regions_std, values='value', names='group', title="지역 언급 비율")
    if PLOTLY_FONT:
        fig3.update_layout(font=dict(family=PLOTLY_FONT))
    st.plotly_chart(fig3, use_container_width=True)

# ---------------------------
# 전처리 규칙 요약 및 주의사항 (간단)
# ---------------------------
with st.expander("전처리 규칙 및 주의사항 (간단)"):
    st.markdown("""
- 모든 데이터는 `date`, `value`, `group(optional)` 형태로 표준화하려 시도했습니다.
- 공개 데이터 로드시 실패할 경우 예시 데이터로 대체되며, 화면 상단에 안내 메시지가 표시됩니다.
- 모든 '미래 날짜'는 앱 실행 로컬 기준(오늘 자정) 이후의 데이터는 자동 제거됩니다.
- 사용자 제공 텍스트는 외부 데이터 없이 파싱만 수행하였으며, 숫자·시간 정보는 원문에 없으므로 생성하지 않았습니다.
    """)

# ---------------------------
# 추가 안내: Kaggle API 사용 관련 안내 (요청 시 필요)
# ---------------------------
with st.expander("Kaggle API 사용 안내 (필요한 경우)"):
    st.markdown("""
**Kaggle 데이터셋을 사용하려면 (요약)**  
1. Kaggle 계정 생성 → 우측 상단 프로필 > Account > 'Create API token' 클릭하여 kaggle.json 파일을 다운로드.  
2. Codespaces / 로컬 환경에서는 `~/.kaggle/kaggle.json`에 파일을 위치시키거나 환경변수 `KAGGLE_CONFIG_DIR`를 설정하세요.  
3. `pip install kaggle` 후 `kaggle datasets download -d <dataset-owner/dataset-name>` 명령으로 다운로드합니다.  
4. Streamlit 앱에서 사용할 때는 다운로드 후 pandas로 읽어 사용하세요.  
(보안: kaggle.json은 절대 공개 리포지토리에 커밋하지 마세요.)
    """)

# ---------------------------
# 끝맺음: 간단한 피드백 요청
# ---------------------------
st.markdown("---")
st.write("앱 생성 완료. 공개 데이터(기상청) 원본 CSV/JSON 다운로드 링크가 있으면 더 정확한 공개 데이터 대시보드를 구성할 수 있습니다.")
