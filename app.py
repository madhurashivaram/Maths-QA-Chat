import os
import numexpr
import gradio as gr
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langchain_openai import ChatOpenAI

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
def get_agent(api_key: str):
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=api_key)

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

    return create_react_agent(llm, tools=tools, prompt=system_prompt)

# ==========================================
# 3. CHAT & STATE HANDLER
# ==========================================
def solve_math(user_message, api_key, chat_history, lc_history):
    if not user_message.strip():
        return "", chat_history, lc_history, ""

    # Check UI input first, fallback to Hugging Face Space Secret if set
    active_key = api_key.strip() if api_key else os.environ.get("OPENAI_API_KEY", "")
    if not active_key:
        chat_history.append({"role": "user", "content": user_message})
        chat_history.append({"role": "assistant", "content": "⚠️ Please enter your OpenAI API Key in the configuration panel first."})
        return "", chat_history, lc_history, "No API Key provided."

    lc_history.append(HumanMessage(content=user_message))
    prev_msg_count = len(lc_history)

    try:
        agent = get_agent(active_key)
        response = agent.invoke({"messages": lc_history})
        new_messages = response["messages"][prev_msg_count:]
        final_reply = response["messages"][-1].content

        # Extract step-by-step tool calls
        steps_log = []
        step_counter = 1
        for step in new_messages:
            if step.type == "ai" and step.tool_calls:
                for tc in step.tool_calls:
                    steps_log.append(f"**Step {step_counter} → Tool Called:** `{tc['name']}({tc['args']})`")
                    step_counter += 1
            elif step.type == "tool":
                steps_log.append(f"**Result:** `{step.content}`")

        formatted_steps = "\n\n".join(steps_log) if steps_log else "No external calculator tool calls required for this turn."
        lc_history.append(AIMessage(content=final_reply))

    except Exception as e:
        final_reply = f"❌ Error running agent: {str(e)}"
        formatted_steps = "Execution failed."

    chat_history.append({"role": "user", "content": user_message})
    chat_history.append({"role": "assistant", "content": final_reply})

    return "", chat_history, lc_history, formatted_steps

def clear_session():
    initial_msg = [{"role": "assistant", "content": "Session cleared! Enter a new math word problem below."}]
    return initial_msg, [], "Cleared."

# ==========================================
# 4. GRADIO UI LAYOUT
# ==========================================
TEST_PROBLEMS = {
    "1. Arithmetic Word Problem #1": "A bakery makes 48 cupcakes in the morning and 36 in the afternoon. If they sell them in boxes of 6, how many full boxes can they make?",
    "2. Arithmetic Word Problem #2": "Sarah has $150. She buys 3 books for $18 each and a backpack for $45. How much money does she have left?",
    "3. Percentage Problem": "A laptop originally costs $1,200. It is on sale for 25% off, and there is an 8% sales tax applied to the discounted price. What is the final price?",
    "4. Simple Algebra": "If 5 times a number decreased by 7 equals 38, what is the number?",
    "5. Complex Algebra (Base Q)": "A rectangular garden has a length that is 4 meters more than twice its width. If the perimeter of the garden is 56 meters, find the width and the length of the garden.",
    "6. 🔗 Follow-Up (Run after #5)": "Using the width and length of that same garden from the previous question, what is its total area? And if fencing costs $15 per meter, how much will it cost to fence the entire perimeter?"
}

with gr.Blocks(title="Step-by-Step Math Solver") as demo:
    gr.Markdown("# 🧮 AI Math Problem Solver (LangGraph Agent + Gradio)")

    # Session State variables (isolated per browser user)
    lc_history_state = gr.State([])

    with gr.Row():
        # Left Sidebar Equivalent
        with gr.Column(scale=1):
            gr.Markdown("### 🔑 API Configuration")
            api_key_input = gr.Textbox(
                label="OpenAI API Key",
                placeholder="sk-...",
                type="password"
            )

            gr.Markdown("### 🧪 Test Suite")
            gr.Markdown("*Click a test button to populate the input box, or run #5 then #6 to test memory.*")
            test_buttons = []
            for label, prompt_text in TEST_PROBLEMS.items():
                btn = gr.Button(label, size="sm")
                test_buttons.append((btn, prompt_text))

            clear_btn = gr.Button("🗑️ Clear Session State", variant="stop")

        # Main Chat Area
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                value=[{"role": "assistant", "content": "Hello! Enter a math word problem below (or pick one from the left panel) and I will solve it step-by-step."}],
                height=450
            )
            with gr.Accordion("🔍 View Latest Agent Step-by-Step Tool Calls", open=False):
                tool_steps_display = gr.Markdown("No calculations run yet.")

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Type your math problem or a follow-up question here...",
                    show_label=False,
                    scale=4
                )
                send_btn = gr.Button("Solve", variant="primary", scale=1)

    # Wire up Test Suite buttons to fill the textbox
    for btn, prompt_text in test_buttons:
        btn.click(fn=lambda p=prompt_text: p, inputs=None, outputs=msg_input)

    # Wire up Send button and Enter key
    send_btn.click(
        fn=solve_math,
        inputs=[msg_input, api_key_input, chatbot, lc_history_state],
        outputs=[msg_input, chatbot, lc_history_state, tool_steps_display]
    )
    msg_input.submit(
        fn=solve_math,
        inputs=[msg_input, api_key_input, chatbot, lc_history_state],
        outputs=[msg_input, chatbot, lc_history_state, tool_steps_display]
    )

    # Wire up Clear button
    clear_btn.click(
        fn=clear_session,
        inputs=None,
        outputs=[chatbot, lc_history_state, tool_steps_display]
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    demo.launch(server_name="0.0.0.0", server_port=port)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
