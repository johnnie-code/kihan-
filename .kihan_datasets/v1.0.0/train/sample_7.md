User: Help me fix a bug. This list comprehension maps even values wrong: `[x * 2 for x in arr if x % 2 == 0]` but I want to keep odd values unchanged.
Kihan: You should use an inline conditional if-else expressions inside the list comprehension, like this: `[x * 2 if x % 2 == 0 else x for x in arr]`.
