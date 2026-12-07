import os
import numexpr
import streamlit as st
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent

# LLM Imports (Choose OpenAI or Hugging Face)
from langchain_openai import ChatOpenAI
# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# ==========================================
# 1. DEFINE THE MATH TOOL
# ==========================================
@tool
def calculator(expression: str) -> str:
    """
    Evaluates a mathematical expression using Python's numexpr library.
    Input must be a valid mathematical string (e.g., '25 * 4 + 10', '(120 * 0.15)', 'sqrt(144)').
    Do NOT pass variables like 'x' or equations with '=' into this tool.
    """
    try:
        result = numexpr.evaluate(expression).item()
        return str(result)
    except Exception as e:
        return f"Error evaluating '{expression}': {str(e)}. Ensure you only pass numbers and standard math operators."

tools = [calculator]

# ==========================================
# 2. INITIALIZE THE LLM & AGENT
# ==========================================
def get_agent():
    # --- OPTION A: OpenAI (Recommended for reliable tool calling) ---
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    # --- OPTION B: Hugging Face (Uncomment to use instead of OpenAI) ---
    # endpoint = HuggingFaceEndpoint(
    #     repo_id="Qwen/Qwen2.5-72B-Instruct",
    #     task="text-generation",
    #     max_new_tokens=512,
    #     temperature=0.01,
    # )
    # llm = ChatHuggingFace(llm=endpoint)

    system_prompt = (
        "You are an expert Math Tutor AI. Your job is to solve math word problems step-by-step.\n"
        "Follow these rules strictly:\n"
        "1. Understand the word problem and identify the knowns and unknowns.\n"
        "2. Check the conversation history! If the user asks a follow-up question referring to a previous problem "
        "(e.g., 'Now what if...', 'Using that answer...', 'Double the width...'), use the values and context from the prior turns.\n"
        "3. Break the solution down into clear, numbered steps (Step 1, Step 2, Step 3...) showing the formula, substitution, and result.\n"
        "4. For EVERY arithmetic calculation, you MUST use the `calculator` tool. Never do math in your head.\n"
        "5. For algebra problems, rearrange the equation symbolically first to isolate the variable, "
        "then pass the numeric expression to the `calculator` tool.\n"
        "6. Clearly state the **Final Answer** at the end."
    )

    agent = create_react_agent(llm, tools=tools, prompt=system_prompt)
    return agent

# ==========================================
# 3. STREAMLIT UI & SESSION STATE SETUP
# ==========================================
st.set_page_config(page_title="Step-by-Step Math Solver", page_icon="🧮", layout="wide")
st.title("🧮 AI Math Problem Solver (Agent + Session State)")

# Initialize Session State variables:
# 1. 'messages': Stores chat UI items including step-by-step tool calls
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hello! Enter a math word problem below (or pick one from the sidebar) and I will solve it step-by-step.",
            "steps": []
        }
    ]

# 2. 'lc_history': Stores clean LangChain HumanMessage/AIMessage objects for Agent memory
if "lc_history" not in st.session_state:
    st.session_state.lc_history = []

# 3. 'qa_history': Stores structured pairs of {question, answer} for the sidebar log
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []

# Sidebar for API Keys, Test Suite, and Stored Q&A History
with st.sidebar:
    st.header("🔑 API Configuration")
    api_key = st.text_input("Enter OpenAI API Key:", type="password")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.divider()
    st.header("🧪 Task 1 Test Suite")
    st.caption("Run tests 1–5 individually, then run Test 6 right after Test 5 to verify Session State memory!")
    
    test_problems = {
        "1. Arithmetic Word Problem #1": "A bakery makes 48 cupcakes in the morning and 36 in the afternoon. If they sell them in boxes of 6, how many full boxes can they make?",
        "2. Arithmetic Word Problem #2": "Sarah has $150. She buys 3 books for $18 each and a backpack for $45. How much money does she have left?",
        "3. Percentage Problem": "A laptop originally costs $1,200. It is on sale for 25% off, and there is an 8% sales tax applied to the discounted price. What is the final price?",
        "4. Simple Algebra": "If 5 times a number decreased by 7 equals 38, what is the number?",
        "5. Complex Algebra (Base Q)": "A rectangular garden has a length that is 4 meters more than twice its width. If the perimeter of the garden is 56 meters, find the width and the length of the garden.",
        "6. 🔗 Follow-Up (Run after #5)": "Using the width and length of that same garden from the previous question, what is its total area? And if fencing costs $15 per meter, how much will it cost to fence the entire perimeter?"
    }

    selected_test = None
    for label, prompt_text in test_problems.items():
        if st.button(label, use_container_width=True):
            selected_test = prompt_text

    st.divider()
    
    # Display Stored Q&A Log from st.session_state.qa_history
    st.header(f"🗂️ Stored Q&A Log ({len(st.session_state.qa_history)})")
    if st.session_state.qa_history:
        for idx, item in enumerate(st.session_state.qa_history, start=1):
            with st.expander(f"Q{idx}: {item['question'][:35]}..."):
                st.markdown(f"**Question:** {item['question']}")
                st.markdown(f"**Answer:** {item['answer']}")
    else:
        st.caption("No questions solved yet.")

    st.divider()
    if st.button("🗑️ Clear Session State", use_container_width=True):
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Session cleared! Enter a new math word problem below.",
                "steps": []
            }
        ]
        st.session_state.lc_history = []
        st.session_state.qa_history = []
        st.rerun()

# ==========================================
# 4. RENDER FULL CONVERSATION & STEP-BY-STEP HISTORY
# ==========================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        # Permanently render the Agent's step-by-step tool calls for every message
        if msg.get("steps"):
            with st.expander("🔍 View Agent Step-by-Step Tool Calls", expanded=False):
                for step_info in msg["steps"]:
                    if step_info["type"] == "tool_call":
                        st.code(f"Step {step_info['step_num']} → Tool Called: {step_info['name']}({step_info['args']})", language="python")
                    elif step_info["type"] == "tool_output":
                        st.info(f"Result: {step_info['content']}")

# ==========================================
# 5. HANDLE NEW USER INPUT & UPDATE STATE
# ==========================================
user_input = st.chat_input("Type your math problem or a follow-up question here...")
prompt_to_run = selected_test if selected_test else user_input

if prompt_to_run:
    if not os.environ.get("OPENAI_API_KEY"):
        st.error("⚠️ Please enter your OpenAI API Key in the sidebar first.")
        st.stop()

    # 1. Append user message to UI state and LangChain memory
    st.session_state.messages.append({"role": "user", "content": prompt_to_run, "steps": []})
    st.session_state.lc_history.append(HumanMessage(content=prompt_to_run))
    
    with st.chat_message("user"):
        st.markdown(prompt_to_run)

    # 2. Invoke the Agent with full conversation history
    with st.chat_message("assistant"):
        with st.spinner("Analyzing context and calculating step-by-step..."):
            agent = get_agent()
            # Track where new messages start so we only extract tool calls for the current turn
            prev_msg_count = len(st.session_state.lc_history)
            
            response = agent.invoke({"messages": st.session_state.lc_history})
            new_messages = response["messages"][prev_msg_count:]
            
            final_reply = response["messages"][-1].content

            # Extract step-by-step tool calls and tool results from this turn
            recorded_steps = []
            step_counter = 1
            for step in new_messages:
                if step.type == "ai" and step.tool_calls:
                    for tc in step.tool_calls:
                        recorded_steps.append({
                            "type": "tool_call",
                            "step_num": step_counter,
                            "name": tc["name"],
                            "args": tc["args"]
                        })
                        step_counter += 1
                elif step.type == "tool":
                    recorded_steps.append({
                        "type": "tool_output",
                        "content": step.content
                    })

    # 3. Save everything into Session State so it persists across reruns
    st.session_state.lc_history.append(AIMessage(content=final_reply))
    st.session_state.messages.append({
        "role": "assistant",
        "content": final_reply,
        "steps": recorded_steps
    })
    st.session_state.qa_history.append({
        "question": prompt_to_run,
        "answer": final_reply
    })
    
    # Rerun cleanly so both the main chat (with steps) and sidebar Q&A log render together
    st.rerun()

