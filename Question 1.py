import math
import time
alpha = 1  # given
beta = 1   # given
U = .5    # asked him in class about initial guess of U, so I think this should be good
def equations_with_trig(r, theta): #sets up equations to solve for
    radial = [
        math.cos(theta)/r, #C1
        math.cos(theta)/r**3, #D1
        (1+3*math.cos(2*theta))/(4*r**2), #C2
        (1+3*math.cos(2*theta))/(4*r**4), #D2
        math.cos(theta)*(-1+5*math.cos(2*theta))/(4*r**3), #C3
        math.cos(theta)*(-1+5*math.cos(2*theta))/(4*r**5)] #D3
    tangential = [
        -math.sin(theta)/(2*r), #C1
        math.sin(theta)/(2*r**3), #D1
        0, #C2
        math.sin(2*theta)/(2*r**4), #D2
        math.sin(theta)*(3+5*math.cos(2*theta))/(16*r**3), #C3
        3/(16*r**5)*math.sin(theta)*(3+5*math.cos(2*theta))] #D3
    return radial, tangential #equations double-checked (idea is that we distribute each individual component)

def equations_with_cancellation(r):
    radial = [
        1/r, #C1
        1/r**3, #D1
        1/(4*r**2), #C2
        1/(4*r**4), #D2
        1/(4*r**3), #C3
        1/(4*r**5)] #D3
    tangential = [
        -1/(2*r), #C1
        1/(2*r**3), #D1
        0, #C2
        1/(2*r**4), #D2
        1/(16*r**3), #C3
        3/(16*r**5)] #D3
    return radial,tangential #returns values for radial and tangential directions without the trig functions effecting coefficient matrix or b vector
# Given values to start Q1
r = 1 #constant throughout
theta = math.pi/4 #placeholder, asks for +/-pi/2 (front and back of squirmer) but singularity occurs (Use without trig for question 1)
radial, tangential = equations_with_cancellation(r)
print(radial)
print(tangential)

n = 6 #number of unknowns
A = [] #start with empty list
for i in range(n): #(0 to 5)
    row = [] #initialize 6 seperate rows
    for j in range(n):
        row.append(0.0) #fill the rows out with columns of all 0's
    A.append(row) #use range of n to create 6x6 (remember start at 0 end at 5)

#C1 and D1 for both
A[0][0] = radial[0] #C1 (1,1) spot
A[0][1] = radial[1] #D1 (1,2) spot

A[1][0] = tangential[0] #C1 (2,1) spot
A[1][1] = tangential[1] #D1 (2,2) spot

#C2 and D2 for both
A[2][2] = radial[2] #C2 (3,3) spot
A[2][3] = radial[3] #D2 (3,4) spot

A[3][2] = tangential[2] #C2 (4,3) spot
A[3][3] = tangential[3] #D2 (4,4) spot

#C3 and D3 for both
A[4][4] = radial[4] #C3 (5,5) spot
A[4][5] = radial[5] #D3 (5,6) spot

A[5][4] = tangential[4] #C3 (6,5) spot
A[5][5] = tangential[5] #D3 (6,6) spot
#overall just filling in our matrix and the radial and tangential components are built from equations_with_cancellation
def create_b_with_trig(U): #gives b in terms of a variable U rather than initially hardcoding each U. This will allow us to alter U later on
    b = [U * math.cos(theta), #b_1
        (1-U) * math.sin(theta), #b_2
        0, #b_3
        (alpha/2) * math.sin(2*theta), #b_4
        0, #b_5
        (beta/8) * math.sin(theta) * (3+5*math.cos(2*theta))] #b_6
    return b #gives me my b vector
#just calls the definition and sets it as required variable
def create_b_with_cancellation(U):
    b = [
        U,
        1-U,
        0,
        alpha/2,
        0,
        beta/8
    ]
    return b
b = create_b_with_cancellation(U)
#we use both seperate b's like the coefficient matrix so that we can have one in terms of trig and one without
print("Coefficient Matrix A | b") #visuallizing matrix to make sure everything is done correctly
for i in range(n): #rows
    for j in range(n): #columns
        print(f"{A[i][j]:10.6f}", end=" ") #loops through different values in matrix, 10.6f represents decimals and formatting to give it a cleaner look
    print(f" | {b[i]:10.6f}") #for b, same as above

def gaussian_elimination(A, b, n, tolerance):  # Direct method
    A = [row[:] for row in A]  # Preserve original matrix [:] slices to creates a copy of each individual row
    b = b[:] #preserves b as specified above with A (no need for a loop since its just one column)
    for i in range(n-1): #goes through each column except for the last one
        p = i #initially looks at diaganol entry
        while p < n and abs(A[p][i]) < tolerance: #arbitrary tolerance just for now allows us to treat an entry as 0, along
            p += 1 #moves down one row in same column looking for a non-zero pivot (based on tolerance)
        if p == n:
            print("No unique Solution")
            return
        if p != i: #switches the rows if diangol entry isn't usable for pivoting
            A[i], A[p] = A[p], A[i] #row swap on A
            b[i], b[p] = b[p], b[i] #row swap on B
        for j in range(i+1, n): #goes through all the rows below the pivot
            factor = A[j][i] / A[i][i] #denoted m when we do it analytically, just shows multiplicative factor
            for k in range(i, n): #starts at i, ends a n-1, goes though all columns starting at pivot column
                A[j][k] = A[j][k] - factor*A[i][k] #does the row operation
            b[j] = b[j] - factor*b[i] #same as above but to b
    if abs(A[n-1][n-1]) < tolerance: #makes sure that diagnol entry is less than our tolerance (ie: bassically zero)
        print("No unique Solution")  # this is the case where p>n on slides
        return
    x = [0.0 for i in range(n)] #gives us the intial x in the Ax=b equation
    x[n-1] = b[n-1] / A[n-1][n-1] #solves for the last unknown
    for i in range(n-2, -1, -1): #moves upward
        total = 0 #initializes each row solution
        for j in range(i+1, n): #goes through each of the previous unknowns to plug in
            total += A[i][j] * x[j] #goes through product of coefficients and x values
        x[i] = (b[i] - total) / A[i][i] #solves the current unknown
    return x #completed vector solution

def relaxation_technique(A,b,tolerance,max_iterations,omega): #same as Gauss-Seidel but with just the omega term to handle the residual
    n = len(b)  # sets up number of unknowns and equations
    x_0 = [0.0 for i in range(n)]  # initial guess of all zeros
    k = 1  # iteration count
    while k <= max_iterations:  # maxes out the number of iterations available and keeps running till we get to it
        x = [0.0 for i in range(n)]  # current approximation
        for i in range(n):  # step 3 of alogrithm
            sum_new = 0  # need two summations (different than Jacobi)
            sum_old = 0  # same idea of sum_old as Jacobi
            for j in range(0, i):  # remember that our first entry is 0 and our last is i-1
                sum_new += A[i][j] * x[j]  # pulled form alogrithm
            # Second summation: previous values
            for j in range(i + 1, n):  # starts at 1 and ends at our last entry
                sum_old += A[i][j] * x_0[j]  # creates same old sum as in Jacobi
            x[i] = (1-omega)*x_0[i] + (omega/A[i][i])*(b[i]-sum_new-sum_old) # again manipulates equations making summations into the defined variables
        error = max(abs(x[i] - x_0[i]) for i in range(n))  # looks at infinity norm and gives us our error values
        if error < tolerance:  # meaning success
            return x, k  # we get the vector and iterations
        k += 1  # if it is not successful on that go we add another iterations
        x_0 = x[:]  # sets new "old' so that we can run it again
    return None, k - 1  # same idea as before just double-checking to make sure we actually got to the iteration

def solve_coefficients(U):
    b = create_b_with_cancellation(U)
    x = gaussian_elimination(A, b, n, 1e-5)
    return x #gives me my coefficients with Gaussian Elimination

print(f"Solution of Direct Method using Gaussian Elimination: {solve_coefficients(U)}")
best_omega = None
best_iterations = 1001
best_solution = None

for i in range(1, 200): #cycles through various i values from 1 to 199
    omega = i/100 #keeps our inequality = or between .01 and 1.99
    solution, iterations = relaxation_technique(A,b,1e-5,1000,omega) #runs the relaxed technique
    if solution is not None and iterations < best_iterations: #gives us an actual solutions with iterations better than any previous in loop
        best_omega = omega #saves the best omega
        best_iterations = iterations #saves the omega that gives us the best iteration and iteration count
        best_solution = solution #gives us the solution as it follows above (everything is in terms of iterations)
print("Optimal Omega:", best_omega) #just to show up after running it
print("Minimum Iterations:", best_iterations) #just to show up after running it
print("Solution using Relaxed Gauss Seidel:", best_solution) #just to show up after running it
#we use the relaxation technique to do this since the Gauss Seidel and Jacobi don't converge (we can look at spectral radius next)

# We need to compare efficiency for question 1, so a time trial is probably the best way to do it, as well as iterations
repetitions = 10000
# Gaussian Elimination
start = time.perf_counter()
for i in range(repetitions): #runs it many times so that we can average the time rather than taking a single value
    gaussian_elimination(A, b, n, 1e-5)
end = time.perf_counter() #stops timer after 10000 different runs
direct_time = (end - start) / repetitions #we take the total time it took - the time it began and divide the quantity by repetitions for average
# Relaxed Gauss-Seidel
start = time.perf_counter()
for i in range(repetitions):
    relaxation_technique(A, b, 1e-5, 1000, best_omega)
end = time.perf_counter()
iterative_time = (end - start) / repetitions #same idea as above but with relaxed iterative method
# Comparing efficiency
print("Average Gaussian Elimination Time:", direct_time)
print("Average Relaxation Time:", iterative_time)
print("Iterative/Direct Time Ratio:", iterative_time/direct_time) #gives us the ratio to report in paper

A1 = [row[0:2] for row in A[0:2]] #matrix 1 A[0:2] selects the rows while row[0:2] selects the columns
A2 = [row[2:4] for row in A[2:4]] #matrix 2
A3 = [row[4:6] for row in A[4:6]] #matrix 3

determinant_A1 = A1[0][0]*A1[1][1] - A1[1][0]*A1[0][1] #1/(ad-bc) on outside
A1_inverse = [[A1[1][1]/determinant_A1, -A1[0][1]/determinant_A1],[-A1[1][0]/determinant_A1, A1[0][0]/determinant_A1]] #flipping diangol and - corners

determinant_A2 = A2[0][0]*A2[1][1] - A2[1][0]*A2[0][1]
A2_inverse = [[A2[1][1]/determinant_A2, -A2[0][1]/determinant_A2], [-A2[1][0]/determinant_A2, A2[0][0]/determinant_A2]]

determinant_A3 = A3[0][0]*A3[1][1] - A3[1][0]*A3[0][1]
A3_inverse = [[A3[1][1]/determinant_A3, -A3[0][1]/determinant_A3],[-A3[1][0]/determinant_A3, A3[0][0]/determinant_A3]]

def infinity_norm(A):
    row_sums = [] #we start by initalizing
    for row in A: #cycle through each row
        total = 0 #resets with each row
        for value in row:
            total += abs(value) #adds up the value in the row
        row_sums.append(total) #keeps a track of each row
    return max(row_sums) #returns largest row sum

def spectral_radius(A):
    return abs((A[0][1]*A[1][0]) / (A[0][0]*A[1][1])) #just take the opposite diagnol and divide by main daignol for each A_1,A_2,A_3

rho_A1 = spectral_radius(A1)
rho_A2 = spectral_radius(A2)
rho_A3 = spectral_radius(A3)
#gives us spectral radius of each
rho_A = max(rho_A1, rho_A2, rho_A3) #takes max of each to give us total

print("Overall Spectral Radius:", rho_A)
norm_A1 = infinity_norm(A1)
norm_A2 = infinity_norm(A2)
norm_A3 = infinity_norm(A3)
norm_A1_inverse = infinity_norm(A1_inverse)
norm_A2_inverse = infinity_norm(A2_inverse)
norm_A3_inverse = infinity_norm(A3_inverse) #solves for the infinity norm of each of our 6 pieces
norm_A = max(norm_A1, norm_A2, norm_A3)
norm_A_inverse = max(norm_A1_inverse, norm_A2_inverse, norm_A3_inverse)
condition_A = norm_A * norm_A_inverse #after taking max of each we want to multiply them out
print("Overall Condition Number:", condition_A)