from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import streamlit as st
from langchain_core.prompts import PromptTemplate, load_prompt

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

st.header("Research Tool")
# Static prompt
# user_input = st.text_input("Enter your prompt")

# Dynamic prompt
paper_input = st.selectbox(
    "Select Research Paper Name",
    [
        "Attention Is All You Need",
        "BERT: Pre-training of Deep Bidirectional Transformers",
        "GPT-3: Language Models are Few Shots Learners",
        "Diffusion Models Beat GANs on Image Synthesis",
    ],
)

style_input = st.selectbox(
    "Select Explaination Style",
    ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"],
)

length_input = st.selectbox(
    "Select Explaination Length",
    ["Short (1-2 paragraph)", "Medium (3-5 paragraph)", "Long (detailed explaination)"],
)

# if user_input:
#     result = model.invoke(user_input)

# Prompt Template
# template = PromptTemplate(
#     template="""
#     Please summarize the research paper titled {paper_input} with the following specifications:
#     Explaination Style: {style_input}
#     Explaination Length: {length_input}
#     1. Mathematical Details:
#         - Include relevant mathematical equations if present in the paper.
#         - Explain the mathematical concepts using simple, intuitive code snippets where applicable.
#     2. Analogies:
#         - Use relateable analogies to simplify complex ideas.

#     If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.
#     Ensure the summary is clear, accurate, and aligned with the provided style and length
#     """,
#     input_variables=["paper_input", "style_input", "length_input"],
#     validate_template=True,
# )

template = load_prompt("prompt.json")

# Fill the placeholders
# prompt = template.invoke(
#     {
#         "length_input": length_input,
#         "paper_input": paper_input,
#         "style_input": style_input,
#     }
# )

if st.button("Summarize"):
    # st.write(result.content)
    chain = template | model
    result = chain.invoke(
        {
            "length_input": length_input,
            "paper_input": paper_input,
            "style_input": style_input,
        }
    )
    st.write(result.content)
