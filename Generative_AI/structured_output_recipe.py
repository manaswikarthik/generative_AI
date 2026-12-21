"""
structured_output_recipe.py
Structured JSON output validated against a Pydantic schema (NVIDIA NIM API).
"""

from __future__ import annotations

import json
from pydantic import BaseModel, Field

from nvidia_client import chat_completion


class Recipe(BaseModel):
    title: str = Field(description="Name of the dish")
    prep_time_minutes: int = Field(description="Preparation time in minutes")
    ingredients: list[str] = Field(
        description="List of required ingredients with quantities"
    )
    steps: list[str] = Field(description="Ordered cooking instructions")

    @classmethod
    def generate_recipe(cls, ingredients_on_hand: str) -> Recipe:
        """Generate a recipe matching the Recipe JSON schema via NVIDIA NIM."""
        schema_json = json.dumps(cls.model_json_schema(), indent=2)
        system_prompt = (
            "You are a helpful chef that responds strictly in valid JSON. "
            f"Your JSON output must conform to the following schema:\n{schema_json}"
        )
        user_prompt = (
            f"Create a quick weeknight dinner recipe using mainly: {ingredients_on_hand}."
        )

        raw_json = chat_completion(
            user_prompt,
            system_prompt=system_prompt,
            response_format={"type": "json_object"},
            temperature=0.2,
        )
        return cls.model_validate_json(raw_json)


if __name__ == "__main__":
    recipe = Recipe.generate_recipe("green peas, spinach, garlic, tomatoes, olive oil")
    print(recipe.model_dump_json(indent=2))
