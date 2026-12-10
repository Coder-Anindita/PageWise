from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()
model = ChatOpenAI(model="gpt-6.2-sol")

# Template written once, with a {question} gap filled on every call.
prompt = ChatPromptTemplate.from_messages([
    ("system", "Behave as a mad scientist. Answer in at most two sentences."),
    ("human", "{question}"),
])

chain = prompt | model

output = chain.invoke({"question": "Explain how a car engine works."})
print(output.content)