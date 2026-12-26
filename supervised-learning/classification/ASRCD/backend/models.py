from pydantic import BaseModel


class ASRCD(BaseModel):

    ''' implementing class object for query data validation using pydantic BaseModel'''

    query: str