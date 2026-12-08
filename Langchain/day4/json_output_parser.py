from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

parser = JsonOutputParser()
template = PromptTemplate(
    template="Give me five facts about {topic} \n {format_instruction}",
    input_variables=["topic"],
    partial_variables={"format_instruction": parser.get_format_instructions()},
)

# prompt = template.format()
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(prompt)
# print(final_result)
# print(type(final_result)) #python treats json as Dict


chain = template | model | parser
result = chain.invoke({"topic":"black hole"})  # we have send dict even it is empty
print(result)
