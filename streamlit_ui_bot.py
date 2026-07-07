import streamlit as st
import requests
import time
import os
import base64
import logging
import warnings
import re
import hashlib
import random
from dotenv import load_dotenv
from datetime import datetime

# ===== 过滤日志警告 =====
logging.getLogger("tornado").setLevel(logging.ERROR)
logging.getLogger("asyncio").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

load_dotenv()

# ==================== 页面配置 ====================
st.set_page_config(page_title="🏥 智械医疗助手", page_icon="🏥", layout="wide")

# ==================== 加载本地背景图片 ====================
def load_local_image_base64(image_path):
    """从本地路径加载图片并转换为base64"""
    try:
        if os.path.exists(image_path):
            with open(image_path, "rb") as f:
                return base64.b64encode(f.read()).decode()
        else:
            print(f"图片不存在: {image_path}")
            return None
    except Exception as e:
        print(f"加载图片失败: {e}")
        return None

# 你的背景图片路径（可自行修改）
BG_IMAGE_PATH = r"D:\testproject\streamlit\bg.jpg"
BG_BASE64 = load_local_image_base64(BG_IMAGE_PATH)

if BG_BASE64:
    FIXED_BG_URL = f"data:image/jpeg;base64,{BG_BASE64}"
else:
    FIXED_BG_URL = "https://c-ssl.duitang.com/uploads/blog/202308/08/bYSAJv01TLxgL2q.jpeg"

# ==================== 主题配置主题颜色 ====================
THEMES = {
    "健康绿": {
        "primary": "#43a047", "secondary": "#66bb6a", "bg": "#f0f7f0",
        "bubble_user": "linear-gradient(135deg, #2d8f2d 0%, #1a7a1a 100%)",
        "bubble_assistant": "#e8f5e9", "sidebar": "#f5faf5",
        "user_text": "#ffffff", "assistant_text": "#1a2e1a",
        "card_bg": "rgba(255,255,255,0.7)"
    },
    "医疗蓝": {
        "primary": "#667eea", "secondary": "#764ba2", "bg": "#f0f4ff",
        "bubble_user": "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "bubble_assistant": "#f0f2f6", "sidebar": "#f8f9fa",
        "user_text": "#ffffff", "assistant_text": "#1a1a2e",
        "card_bg": "rgba(255,255,255,0.7)"
    },
    "樱花粉": {
        "primary": "#f06292", "secondary": "#ba68c8", "bg": "#fef6f6",
        "bubble_user": "linear-gradient(135deg, #f06292 0%, #ba68c8 100%)",
        "bubble_assistant": "#fce4e4", "sidebar": "#fefafa",
        "user_text": "#ffffff", "assistant_text": "#3d1a2e",
        "card_bg": "rgba(255,255,255,0.7)"
    },
    "海洋蓝": {
        "primary": "#0288d1", "secondary": "#4fc3f7", "bg": "#f0f6fa",
        "bubble_user": "linear-gradient(135deg, #0288d1 0%, #4fc3f7 100%)",
        "bubble_assistant": "#e1f5fe", "sidebar": "#f5fafc",
        "user_text": "#ffffff", "assistant_text": "#012a4a",
        "card_bg": "rgba(255,255,255,0.7)"
    },
    "梦幻紫": {
        "primary": "#9c27b0", "secondary": "#ce93d8", "bg": "#f6f0fa",
        "bubble_user": "linear-gradient(135deg, #9c27b0 0%, #ce93d8 100%)",
        "bubble_assistant": "#f3e5f5", "sidebar": "#faf5fc",
        "user_text": "#ffffff", "assistant_text": "#2d1a3e",
        "card_bg": "rgba(255,255,255,0.7)"
    },
    "暗夜紫": {
        "primary": "#7c4dff", "secondary": "#b388ff", "bg": "#1a1a2e",
        "bubble_user": "linear-gradient(135deg, #7c4dff 0%, #b388ff 100%)",
        "bubble_assistant": "#2d2d44", "sidebar": "#252535",
        "user_text": "#ffffff", "assistant_text": "#e8e0f0",
        "card_bg": "rgba(255,255,255,0.1)"
    }
}

# ==================== 工具函数 ====================
def clean_question(text):
    emoji_pattern = re.compile(
        "[\U0001F600-\U0001F64F\U0001F300-\U0001F5FF\U0001F680-\U0001F6FF"
        "\U0001F700-\U0001F77F\U0001F780-\U0001F7FF\U0001F800-\U0001F8FF"
        "\U0001F900-\U0001F9FF\U0001FA00-\U0001FA6F\U0001FA70-\U0001FAFF]+",
        flags=re.UNICODE
    )
    return emoji_pattern.sub('', text).strip()

# ==================== 初始化会话状态 ====================
defaults = {
    "messages": [],
    "quick_index": 0,
    "pending_question": "",
    "user_avatar": "👤",           # 默认表情
    "avatar_base64": None,         # 上传图片的base64
    "theme": "健康绿",
    "backend_url": "http://127.0.0.1:6066/chat",
    "model": "qwen-plus",
    "temperature": 0.7,
    "top_p": 0.8,
    "max_tokens": 1024,
    "stream": True,
    "use_medical_data": True,
    "top_k": 3,
    "sys_prompt": "你是一个专业的医疗健康助手。请基于医学常识回答用户问题，语气要温和、严谨。如果问题涉及紧急病情，请建议用户立即就医。",
    "username": "",
    "feedback_count": 0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# 初始化欢迎语
if not st.session_state.messages:
    welcome_msgs = [
            "❤ 亲爱的小伙伴，你好呀！我是你的专属医疗小天使～ 有什么身体上的小困扰，都可以悄悄告诉我哦，我会用最温柔的方式为你解答！",
            "🌟 嗨～ 你好呀！我是你的24小时健康小卫士，随时待命为你服务！不管是身体的小信号还是健康的小困惑，都可以放心跟我聊～",
            "☀ 阳光正好，微风不燥～ 亲爱的朋友，很高兴见到你！我是你的健康小太阳，无论遇到什么健康困扰，都请放心告诉我，我会用最专业的知识和最温暖的心陪伴你！",
            "🌺 你的健康是我最大的牵挂～ 欢迎来到这个温暖的小窝！我是你的专属医疗守护者，愿你在这里收获安心与力量，我们一起面对每一个小问题！",
            "💖 嘿！你很重要，你的健康更重要～ 我是24小时在线的暖心小医助，随时倾听你的声音，用爱和专业守护你的每一天！"
    ]
    st.session_state.messages.append({
        "role": "assistant",
        "content": random.choice(welcome_msgs),
        "time": datetime.now().strftime("%H:%M")
    })

theme = THEMES[st.session_state.theme] #主题颜色储存
AI_AVATAR = "🤖"

# ==================== 快速提问池 ====================
QUICK_QUESTIONS = [
    "😷 肝癌晚期的症状都会有哪些？",
    "💊 得了胃癌应该如何治疗？",
    "🫁 得了口腔癌有什么症状？",
    "🍭 小儿肥胖超重该如何治疗？",
    "❤️ 年轻人高血压吃什么药啊？",
    "🩺 如何救治高血压？",
    "🫘 肾结石都会有什么症状？",
    "🧠 多次发烧引起癫痫怎么办呢？",
    "💉 药物化疗有什么副作用？",
    "🚬 吸烟与不吸烟肺癌高几倍？",
]

# ==================== CSS ====================
st.markdown(f"""
<style>
.stApp {{
    background: {theme["bg"]} !important;
    background-image: url("{FIXED_BG_URL}") !important;
    background-size: cover !important;
    background-position: center !important;
    background-attachment: fixed !important;
}}
.stApp::before {{
    content: '';
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    bottom: 0;
    background: rgba(255,255,255,0.7);
    backdrop-filter: blur(3px);
    z-index: -1;
}}
.stApp > header {{
    background: transparent !important;
}}
.block-container {{
    padding-top: 4.5rem !important;
    padding-bottom: 0.3rem !important;
    max-width: 100% !important;
}}

.main-title {{
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, {theme["primary"]} 0%, {theme["secondary"]} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    text-align: center;
    padding: 0.3rem 0;
}}
.sub-title {{
    text-align: center;
    color: {theme["primary"]};
    opacity: 0.7;
    font-size: 0.9rem;
    margin-bottom: 0.5rem;
}}

.status-bar {{
    display: flex;
    justify-content: space-between;
    padding: 6px 16px;
    background: {theme["card_bg"]};
    backdrop-filter: blur(10px);
    border-radius: 12px;
    margin-bottom: 0.5rem;
    border: 1px solid rgba(0,0,0,0.05);
    flex-wrap: wrap;
    gap: 6px;
}}
.status-item {{
    font-size: 0.8rem;
    color: {theme["assistant_text"]};
    opacity: 0.8;
}}
.status-item strong {{
    color: {theme["primary"]};
}}

.chat-row {{ display: flex; margin: 6px 0; animation: fadeIn 0.3s ease; }}
.user-row {{ justify-content: flex-end; }}
.assistant-row {{ justify-content: flex-start; }}

.user-message {{
    background: {theme["bubble_user"]};
    color: {theme["user_text"]};
    padding: 10px 16px;
    border-radius: 16px 16px 4px 16px;
    max-width: 80%;
    line-height: 1.6;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}}
.assistant-message {{
    background: {theme["bubble_assistant"]};
    color: {theme["assistant_text"]};
    padding: 12px 18px;
    border-radius: 16px 16px 16px 4px;
    max-width: 80%;
    border: 1px solid rgba(0,0,0,0.06);
    line-height: 1.8;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}}
.msg-time {{
    font-size: 0.5rem;
    opacity: 0.5;
    margin-top: 3px;
    display: block;
}}
.user-time {{ text-align: right; color: rgba(255,255,255,0.6); }}
.assistant-time {{ text-align: left; color: #999; }}

.user-avatar-emoji {{ font-size: 34px; margin-left: 8px; line-height: 1; }}
.user-avatar-img {{
    border-radius: 50%;
    border: 3px solid {theme["primary"]};
    width: 40px;
    height: 40px;
    object-fit: cover;
    margin-left: 8px;
    flex-shrink: 0;
}}

.assistant-avatar {{ font-size: 30px; margin-right: 8px; margin-top: 4px; line-height: 1; }}

[data-testid="stSidebar"] {{
    background: {theme["sidebar"]} !important;
}}
.sidebar-header {{
    text-align: center;
    color: {theme["primary"]};
    font-size: 1.3rem;
    font-weight: 700;
    padding-bottom: 0.4rem;
    border-bottom: 3px solid {theme["primary"]};
    margin-bottom: 0.8rem;
}}
.sidebar-card {{
    background: {theme["card_bg"]};
    backdrop-filter: blur(8px);
    padding: 0.6rem 1rem;
    border-radius: 10px;
    margin: 0.4rem 0;
    border-left: 4px solid {theme["primary"]};
}}

.stButton>button {{
    background: linear-gradient(135deg, {theme["primary"]} 0%, {theme["secondary"]} 100%);
    color: white !important;
    border: none !important;
    border-radius: 20px !important;
    font-weight: 500 !important;
    transition: all 0.3s ease !important;
    padding: 0.4rem 1rem !important;
}}
.stButton>button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 4px 15px rgba(0,0,0,0.2) !important;
}}

.stChatInput > div {{
    border-radius: 25px !important;
    border: 2px solid {theme["primary"]} !important;
    background: rgba(255,255,255,0.8) !important;
    backdrop-filter: blur(4px) !important;
}}
.stChatInput > div:focus-within {{
    border-color: {theme["secondary"]} !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08) !important;
}}

.custom-divider {{
    border: none;
    height: 2px;
    background: linear-gradient(90deg, transparent, {theme["primary"]}, {theme["secondary"]}, {theme["primary"]}, transparent);
    margin: 0.6rem 0;
    border-radius: 10px;
    opacity: 0.4;
}}

@keyframes fadeIn {{
    from {{ opacity: 0; transform: translateY(6px); }}
    to {{ opacity: 1; transform: translateY(0); }}
}}
@keyframes blink {{
    0%, 100% {{ opacity: 1; }}
    50% {{ opacity: 0; }}
}}
.cursor-blink {{
    animation: blink 0.8s infinite;
    color: {theme["primary"]};
    font-weight: bold;
}}

::-webkit-scrollbar {{ width: 5px; }}
::-webkit-scrollbar-track {{ background: {theme["bg"]}; }}
::-webkit-scrollbar-thumb {{ background: {theme["primary"]}; border-radius: 8px; }}
::-webkit-scrollbar-thumb:hover {{ background: {theme["secondary"]}; }}
</style>
""", unsafe_allow_html=True)

# ==================== 渲染函数 ====================
def render_user(content, time_str):
    # 判断是否显示图片头像
    if st.session_state.avatar_base64:
        avatar = f'<img src="data:image/png;base64,{st.session_state.avatar_base64}" class="user-avatar-img" alt="avatar">'
    else:
        avatar = f'<span class="user-avatar-emoji">{st.session_state.user_avatar}</span>'

    st.markdown(
        f'<div class="chat-row user-row">'
        f'<div class="user-message">{content}<span class="msg-time user-time">{time_str}</span></div>'
        f'{avatar}'
        f'</div>',
        unsafe_allow_html=True
    )

def render_assistant(content, time_str, msg_id=None):
    st.markdown(
        f'<div class="chat-row assistant-row">'
        f'<div class="assistant-avatar">{AI_AVATAR}</div>'
        f'<div class="assistant-message">{content}<span class="msg-time assistant-time">{time_str}</span></div>'
        f'</div>',
        unsafe_allow_html=True
    )

    if msg_id:
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("👍 有帮助", key=f"like_{msg_id}", use_container_width=True):
                try:
                    resp = requests.post("http://127.0.0.1:6066/feedback", json={"message_id": msg_id, "rating": 1}, timeout=2)
                    if resp.status_code == 200:
                        st.success("✅ 感谢您的反馈！")
                        st.session_state.feedback_count += 1
                    else:
                        st.warning("⚠️ 反馈发送失败")
                except:
                    st.error("❌ 连接失败")
        with col2:
            if st.button("👎 需改进", key=f"dislike_{msg_id}", use_container_width=True):
                try:
                    resp = requests.post("http://127.0.0.1:6066/feedback", json={"message_id": msg_id, "rating": 0}, timeout=2)
                    if resp.status_code == 200:
                        st.success("✅ 我们会努力改进！")
                        st.session_state.feedback_count += 1
                    else:
                        st.warning("⚠️ 反馈发送失败")
                except:
                    st.error("❌ 连接失败")
        with col3:
            if st.button("📋 复制", key=f"copy_{msg_id}", use_container_width=True):
                content_escaped = content.replace("`", "\\`").replace("$", "\\$")
                copy_script = f"""
                <script>
                (function() {{
                    const text = `{content_escaped}`;
                    if (navigator.clipboard && navigator.clipboard.writeText) {{
                        navigator.clipboard.writeText(text).then(function() {{
                            console.log('复制成功');
                        }}).catch(function(err) {{
                            console.error('复制失败:', err);
                            const ta = document.createElement('textarea');
                            ta.value = text;
                            document.body.appendChild(ta);
                            ta.select();
                            document.execCommand('copy');
                            document.body.removeChild(ta);
                        }});
                    }} else {{
                        const ta = document.createElement('textarea');
                        ta.value = text;
                        document.body.appendChild(ta);
                        ta.select();
                        document.execCommand('copy');
                        document.body.removeChild(ta);
                    }}
                }})();
                </script>
                """
                st.components.v1.html(copy_script, height=0)
                st.success("✅ 已复制到剪贴板！")

def render_streaming(placeholder, text, streaming=False):
    cursor = '<span class="cursor-blink">▌</span>' if streaming else ''
    placeholder.markdown(
        f'<div class="chat-row assistant-row">'
        f'<div class="assistant-avatar">{AI_AVATAR}</div>'
        f'<div class="assistant-message">{text}{cursor}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

# ==================== 聊天请求 ====================
def send_request(text):
    now = datetime.now().strftime("%H:%M")
    st.session_state.messages.append({"role": "user", "content": text, "time": now})
    render_user(text, now)

    with st.spinner("AI 医生正在检索医疗知识库并思考中..."):
        try:
            resp = requests.post(
                st.session_state.backend_url,
                json={
                    "query": text,
                    "sys_prompt": st.session_state.sys_prompt,
                    "history": st.session_state.messages[-4:],
                    "model": st.session_state.model,
                    "temperature": st.session_state.temperature,
                    "top_p": st.session_state.top_p,
                    "max_tokens": st.session_state.max_tokens,
                    "stream": st.session_state.stream,
                    "use_medical_data": st.session_state.use_medical_data,
                    "top_k": st.session_state.top_k
                },
                stream=st.session_state.stream,
                timeout=180
            )

            if resp.status_code != 200:
                st.error(f"❌ 请求失败：{resp.status_code}")
                return

            full_text = ""
            placeholder = st.empty()

            if st.session_state.stream:
                # 流式输出：逐块接收并渲染
                for chunk in resp.iter_content(chunk_size=10, decode_unicode=True):
                    if chunk:
                        full_text += chunk
                        render_streaming(placeholder, full_text, True)
                render_streaming(placeholder, full_text, False)
            else:
                # 非流式输出：从 JSON 响应中提取 content，并用 Markdown 渲染
                try:
                    data = resp.json()
                    full_text = data.get("content", "")
                except:
                    full_text = resp.text
                # 使用 markdown 渲染非流式输出
                placeholder.markdown(
                    f'<div class="chat-row assistant-row">'
                    f'<div class="assistant-avatar">{AI_AVATAR}</div>'
                    f'<div class="assistant-message">{full_text}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            msg_id = hashlib.md5((text + str(time.time_ns())).encode()).hexdigest()
            st.session_state.messages.append({
                "role": "assistant",
                "content": full_text,
                "time": datetime.now().strftime("%H:%M"),
                "id": msg_id
            })
            st.rerun()

        except requests.exceptions.ConnectionError:
            st.error("❌ 无法连接到后端服务，请确认 FastAPI 服务已启动！")
        except Exception as e:
            st.error(f"❌ 发生错误：{str(e)}")

# ==================== 生成摘要 ====================
def generate_summary():
    if len(st.session_state.messages) < 3:
        st.warning("💡 对话内容太少，至少需要3条消息才能生成摘要")
        return
    with st.spinner("📝 正在生成摘要..."):
        try:
            resp = requests.post(
                "http://127.0.0.1:6066/summary",
                json={"history": st.session_state.messages[-10:]},
                timeout=30
            )
            if resp.status_code == 200:
                summary = resp.json().get("summary", "")
                if summary:
                    st.success("📝 对话摘要已生成！")
                    st.info(f"💡 {summary}")
                else:
                    st.warning("⚠️ 生成摘要失败，请重试")
            else:
                st.error(f"❌ 摘要生成失败：{resp.status_code}")
        except Exception as e:
            st.error(f"❌ 连接错误：{e}")

# ==================== 侧边栏 ====================
with st.sidebar:
    st.markdown('<div class="sidebar-header">⚙️ 配置中心</div>', unsafe_allow_html=True)

    # 用户名
    st.markdown("**👤 用户信息**")
    username = st.text_input(
        "昵称",
        value=st.session_state.username,
        placeholder="输入你的名字~",
        key="username_input",
        label_visibility="collapsed"
    )
    if username:
        st.session_state.username = username
        st.caption(f"👋 你好，{username}！")

    st.divider()

    # ===== 新增：头像上传 + 表情选择 =====
    st.markdown("**🎨 头像**")

    # 显示当前头像预览
    if st.session_state.avatar_base64:
        st.markdown(f'''
        <div style="display:flex; justify-content:center; margin:6px 0;">
            <img src="data:image/png;base64,{st.session_state.avatar_base64}" 
                 style="border-radius:50%; border:4px solid {theme['primary']}; width:80px; height:80px; object-fit:cover;">
        </div>
        ''', unsafe_allow_html=True)
    else:
        st.markdown(f'<div style="font-size:64px; text-align:center; margin:6px 0;">{st.session_state.user_avatar}</div>', unsafe_allow_html=True)

    # 上传图片
    uploaded_avatar = st.file_uploader(  #接受图像函数，读取二进制转换为base64
        "📤 上传头像图片",
        type=["jpg", "png", "jpeg"],
        key="avatar_uploader",
        label_visibility="collapsed"
    )
    if uploaded_avatar is not None:
        img_bytes = uploaded_avatar.getvalue()
        new_base64 = base64.b64encode(img_bytes).decode()
        if new_base64 != st.session_state.avatar_base64:
            st.session_state.avatar_base64 = new_base64
            st.session_state.user_avatar = "IMG"  # 标记为图片模式
            st.rerun()

    # 表情选择
    with st.expander("😊 或选择表情", expanded=False):
        emojis = ["👤", "👩", "👨", "👧", "👦", "🐱", "🐶", "🦊", "🐼", "🐨",
                  "🦄", "🌈", "⭐", "🌸", "🌻", "🍭", "🎀", "💖", "🌟", "😊",
                  "🤗", "🧑‍⚕️", "💪", "🧠", "❤️", "💚"]
        cols = st.columns(6)
        for i, emoji in enumerate(emojis):
            with cols[i % 6]:
                if st.button(emoji, key=f"av_{i}", use_container_width=True):
                    st.session_state.user_avatar = emoji
                    st.session_state.avatar_base64 = None  # 清除图片
                    st.rerun()

    # 恢复默认
    if st.button("🔄 恢复默认头像", use_container_width=True):
        st.session_state.user_avatar = "👤"
        st.session_state.avatar_base64 = None
        st.rerun()

    st.divider()

    # 主题颜色调用
    st.markdown("**🎨 界面主题**")
    selected = st.selectbox(
        "选择主题",
        list(THEMES.keys()),
        index=list(THEMES.keys()).index(st.session_state.theme),
        key="theme_selector",
        label_visibility="collapsed"
    )
    if selected != st.session_state.theme:
        st.session_state.theme = selected
        st.rerun()

    st.divider()

    # 后端
    st.markdown("**🔗 后端服务**")
    try:
        health_resp = requests.get("http://127.0.0.1:6066/health", timeout=2)
        if health_resp.status_code == 200:
            st.success("🟢 后端运行正常")
        else:
            st.warning("🟡 后端响应异常")
    except:
        st.error("🔴 后端未连接")

    st.divider()

    # 模型参数
    with st.expander("🤖 模型参数", expanded=False):
        st.session_state.model = st.selectbox(
            "模型选择",
            ["qwen-plus", "qwen-max", "qwen-turbo", "qwen-long"],
            index=["qwen-plus", "qwen-max", "qwen-turbo", "qwen-long"].index(st.session_state.model),
            key="model_select"
        )
        st.session_state.temperature = st.slider(
            "温度", 0.0, 2.0, st.session_state.temperature, 0.1, key="temp_slider"
        )
        st.session_state.top_p = st.slider(
            "Top P", 0.0, 1.0, st.session_state.top_p, 0.1, key="topp_slider"
        )
        st.session_state.max_tokens = st.slider(
            "最大长度", 256, 4096, st.session_state.max_tokens, 128, key="max_slider"
        )
        st.session_state.stream = st.checkbox(
            "流式输出", st.session_state.stream, key="stream_checkbox"
        )

    # RAG
    with st.expander("📚 RAG知识库", expanded=False):
        st.session_state.use_medical_data = st.checkbox(
            "启用向量检索", st.session_state.use_medical_data, key="rag_checkbox"
        )
        st.session_state.top_k = st.slider(
            "检索条数", 1, 8, st.session_state.top_k, 1, key="topk_slider"
        )

    # 系统提示
    st.markdown("**🧠 系统提示**")
    st.text_area(
        "系统提示词",
        value=st.session_state.sys_prompt,
        height=70,
        key="sys_prompt_textarea",
        label_visibility="collapsed"
    )
    if "sys_prompt_textarea" in st.session_state:
        st.session_state.sys_prompt = st.session_state.sys_prompt_textarea

    st.divider()

    # 高级功能
    st.markdown("**⚡ 高级功能**")
    if st.button("📝 生成对话摘要", use_container_width=True):
        generate_summary()

    st.divider()

    # 统计
    st.markdown("**📊 对话统计**")
    st.caption(f"💬 总消息: {len(st.session_state.messages)}")
    user_msgs = sum(1 for m in st.session_state.messages if m["role"] == "user")
    ai_msgs = sum(1 for m in st.session_state.messages if m["role"] == "assistant")
    st.caption(f"👤 用户消息: {user_msgs}")
    st.caption(f"🤖 AI消息: {ai_msgs}")
    st.caption(f"📝 反馈数: {st.session_state.feedback_count}")

    st.divider()

    if st.button("🧹 清空对话", use_container_width=True):
        st.session_state.messages = []
        welcome_msgs = [
            "❤ 亲爱的小伙伴，你好呀！我是你的专属医疗小天使～ 有什么身体上的小困扰，都可以悄悄告诉我哦，我会用最温柔的方式为你解答！",
            "🌟 嗨～ 你好呀！我是你的24小时健康小卫士，随时待命为你服务！不管是身体的小信号还是健康的小困惑，都可以放心跟我聊～",
            "☀ 阳光正好，微风不燥～ 亲爱的朋友，很高兴见到你！我是你的健康小太阳，无论遇到什么健康困扰，都请放心告诉我，我会用最专业的知识和最温暖的心陪伴你！",
            "🌺 你的健康是我最大的牵挂～ 欢迎来到这个温暖的小窝！我是你的专属医疗守护者，愿你在这里收获安心与力量，我们一起面对每一个小问题！",
            "💖 嘿！你很重要，你的健康更重要～ 我是24小时在线的暖心小医助，随时倾听你的声音，用爱和专业守护你的每一天！"
        ]
        st.session_state.messages.append({
            "role": "assistant",
            "content": random.choice(welcome_msgs),
            "time": datetime.now().strftime("%H:%M")
        })
        st.session_state.quick_index = 0
        st.rerun()

# ==================== 主界面 ====================
st.markdown('<div class="main-title">🏥 智械医疗对话助手</div>', unsafe_allow_html=True)
st.markdown(f'<div class="sub-title">基于千问大模型 + BGE向量FAISS RAG 的智能健康咨询</div>', unsafe_allow_html=True)

# 状态栏
status_cols = st.columns([2, 1.2, 1, 1.2])
with status_cols[0]:
    st.markdown(f'<div class="status-item">💬 <strong>{len(st.session_state.messages)}</strong> 条消息</div>', unsafe_allow_html=True)
with status_cols[1]:
    st.markdown(f'<div class="status-item">👤 <strong>{st.session_state.username if st.session_state.username else "访客"}</strong></div>', unsafe_allow_html=True)
with status_cols[2]:
    st.markdown(f'<div class="status-item">🟢 <strong>在线</strong></div>', unsafe_allow_html=True)
with status_cols[3]:
    st.markdown(f'<div class="status-item">🎨 <strong>{st.session_state.theme}</strong></div>', unsafe_allow_html=True)

st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

# 聊天区域
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        if msg["role"] == "user":
            render_user(msg["content"], msg.get("time", ""))
        else:
            msg_id = msg.get("id", None)
            render_assistant(msg["content"], msg.get("time", ""), msg_id)

# 快速提问
st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)

idx = st.session_state.quick_index
questions = QUICK_QUESTIONS[idx:idx+3]
while len(questions) < 3:
    questions.append(QUICK_QUESTIONS[len(questions) % len(QUICK_QUESTIONS)])

cols = st.columns([1, 1, 1, 0.35])
for i, q in enumerate(questions):
    with cols[i]:
        if st.button(f"💡 {q}", key=f"quick_q_{i}", use_container_width=True):
            st.session_state.pending_question = clean_question(q)
            st.session_state.quick_index = (idx + 3) % len(QUICK_QUESTIONS)
            st.rerun()

with cols[3]:
    if st.button("🔄", key="refresh_quick", use_container_width=True):
        st.session_state.quick_index = (idx + 3) % len(QUICK_QUESTIONS)
        st.rerun()

# 输入框
if prompt := st.chat_input("💬 输入您的医疗健康问题...", key="chat_input_main"):
    send_request(prompt)
    st.rerun()

# 处理快捷提问
if st.session_state.pending_question:
    q = st.session_state.pending_question
    st.session_state.pending_question = ""
    send_request(q)
    st.rerun()

# 页脚
st.markdown('<hr class="custom-divider">', unsafe_allow_html=True)
st.markdown(
    f'<p style="text-align:center; color:{theme["primary"]}; opacity:0.6; font-size:0.8rem;">'
    '🏥 智械医疗助手 v3.3 💙 健康守护每一天<br>'
    '⚠️ 本回答仅作科普，如有不适请及时就医'
    '</p>',
    unsafe_allow_html=True
)
