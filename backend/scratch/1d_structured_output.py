from dotenv import load_dotenv
from langchain_openai import ChatOpenAI 
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel,Field
from typing import TypedDict,Literal

load_dotenv()
model = ChatOpenAI(model="gpt-6.2-sol")

class Reply(BaseModel):
    answer: str = Field(description="The model's answer to the question.")
    confidence: Literal["high", "medium", "low"]  = Field(description="The model's confidence in its answer.")
    meta: str = Field(description="Any additional metadata the model wants to include.") 

structured_model=model.with_structured_output(Reply)


prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer the user's question accurately and rate your confidence."),
    ("human", "{question}"),
])



chain = prompt | structured_model
output = chain.invoke({"question": "Explain how a car engine works."})
print(output)


