def multiply_matrices(A, B):
  # Check if multiplication is valid: columns of A must equal rows of B
  if len(A[0]) != len(B):
    raise ValueError(
        "Number of columns in A must equal number of rows in B."
    )

  rows_A = len(A)
  cols_A = len(A[0])
  cols_B = len(B[0])

  # Initialize the result matrix with zeros (dimensions: rows_A x cols_B)
  result = [[0 for _ in range(cols_B)] for _ in range(rows_A)]

  # Perform multiplication
  for i in range(rows_A):  # Iterate through rows of A
    for j in range(cols_B):  # Iterate through columns of B
      for k in range(cols_A):  # Iterate through elements to sum products
        result[i][j] += A[i][k] * B[k][j]

  return result


# Example usage
A = [[12, 7, 3], [4, 5, 6], [7, 8, 9]]

B = [[5, 8, 1, 2], [6, 7, 3, 0], [4, 5, 9, 1]]

product = multiply_matrices(A, B)
for row in product:
  print(row)
