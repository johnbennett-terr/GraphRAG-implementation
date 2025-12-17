# data_types.py
from typing import TypedDict, List, Dict, Union

class EntityObject(TypedDict):
    name: str
    type: str
    description: str

class RelationshipEntityRef(TypedDict):
    name: str

class RelationshipObject(TypedDict):
    from_entity: RelationshipEntityRef
    to_entity: RelationshipEntityRef
    label: str
    strength: float

class Entity(TypedDict):
    type: str # Should be "entity"
    object: EntityObject

class Relationship(TypedDict):
    type: str # Should be "relationship"
    object: RelationshipObject

Object = Union[Entity, Relationship] # Define the union type
Summary = Dict # Placeholder for now if needed later
ObjectType = str # Placeholder if needed