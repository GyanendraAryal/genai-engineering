from pydantic import BaseModel, EmailStr, Field
from typing import Optional


class Student(BaseModel):
    name: str = "Gyanendra"
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=10, default=6, description="A decimal value representing the cgpa of the student")


new_student = {
    "age": "23",  # Pydantic does implicit conversion here and gives us int even it is string
    "email": "abc@gmail.com",
    # "cgpa":5
}

student = Student(**new_student)
# print(type(student))
print(student)
print(type(student))
print(dict(student))
print(student.model_dump_json())
