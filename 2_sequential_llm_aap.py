from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

os.environ['LANGCHAIN_PROJECT'] = "Sequential LLM with 2 prompts"

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a detailed report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 = ChatOpenAI(model="gpt-4")

model2 = ChatOpenAI(model="gpt-4o-mini")

parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

config = {
    "run_name":"New Sequential App",
    "tags":["new app","demo testing"],
    "metadata":{"model1":"gpt-4","model2":"gpt-4o-mini"}
}

result = chain.invoke({'topic': 'Heath services in India'},config=config)

print(result)