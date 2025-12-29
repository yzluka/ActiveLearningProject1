import random, string

def generate_random_sequence(length=10):
    # Define the character pool (uppercase, lowercase, and digits)
    characters = string.ascii_letters + string.digits
    
    # Randomly choose characters from the pool
    random_sequence = ''.join(random.choice(characters) for _ in range(length))
    
    return random_sequence