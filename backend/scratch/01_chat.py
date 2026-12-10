from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()
model=ChatOpenAI(model="gpt-6.2-sol")
output=model.invoke("Hello, how are you?")
print(output.content)