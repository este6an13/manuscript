from sympy import (
    IndexedBase,
    Pow,
    Product,
    Sum,
    collect,
    diff,
    expand,
    expand_log,
    factor_terms,
    log,
    solve,
    symbols,
)


# Computing MLE symbolically for a Bernoulli RV using sympy
# The goal is to replicate the pen-and-paper derivation
# I chose Bernoulli since it's the simplest case : tossing a coin
def be_mle():
    # Declaring the symbols
    p = symbols("p")  # the parameter of the distribution : Be(p) : prob of heads
    n, i = symbols("n i", positive=True)  # n is the number of samples, i is an index
    X = IndexedBase("X", integer=True)  # our samples :  X[i] = k_i : k_i \in {0, 1}
    k = symbols("k", nonnegative=True, integer=True)  # number of heads

    pmf = Pow(p, X[i]) * Pow(1 - p, 1 - X[i])  # PMF of Bernoulli distribution
    print(pmf)  # >> p**X[i]*(1 - p)**(1 - X[i])

    L = Product(pmf, (i, 1, n))  # likelihood : joint distribution of iid RVs
    print(L)  # >> Product(p**X[i]*(1 - p)**(1 - X[i]), (i, 1, n))

    # Deriving the log-likelihood in its simplest expression
    ℓ0 = log(L)  # log-likelihood
    print(ℓ0)  # >> log(Product(p**X[i]*(1 - p)**(1 - X[i]), (i, 1, n)))
    ℓ1 = expand_log(ℓ0, force=True)  # expand log of prod as a sum
    print(ℓ1)  # >> Sum((1 - X[i])*log(1 - p) + log(p)*X[i], (i, 1, n))
    ℓ2 = expand(ℓ1)  # expand the sum itself
    print(
        ℓ2
    )  # >> Sum(log(p)*X[i], (i, 1, n)) + Sum(-log(1 - p)*X[i], (i, 1, n)) + Sum(log(1 - p), (i, 1, n))
    ℓ3 = factor_terms(ℓ2)  # factor out terms not depending on i : log(p), log(1-p)
    print(
        ℓ3
    )  # >> log(p)*Sum(X[i], (i, 1, n)) + log(1 - p)*Sum(1, (i, 1, n)) - log(1 - p)*Sum(X[i], (i, 1, n))
    ℓ4 = ℓ3.doit()  # evaluate sums that can be computed: Sum(1, (i, 1, n)) = n
    print(
        ℓ4
    )  # >> n*log(1 - p) + log(p)*Sum(X[i], (i, 1, n)) - log(1 - p)*Sum(X[i], (i, 1, n))
    ℓ5 = ℓ4.subs(Sum(X[i], (i, 1, n)), k)  # substitute Sum(X[i], (i, 1, n)) with k
    print(ℓ5)  # >> k*log(p) - k*log(1 - p) + n*log(1 - p)
    ℓ = collect(ℓ5, log(1 - p))  # factor in coefficients of log(1 - p)
    print(ℓ)  # >> k*log(p) + (-k + n)*log(1 - p)

    # Differentiate ℓ with respect to the param p : dℓ/dp
    dℓdp = diff(ℓ, p)
    print(dℓdp)  # >> k/p - (-k + n)/(1 - p)

    # find MLE by solving dℓdp = 0 for the param p
    mle = solve(dℓdp, p)  # solve dℓdp = 0 for p
    print(mle)  # >> [k/n]

    # check concavity to verify it's the maximum
    d2ℓdp2 = diff(dℓdp, p)  # calculate the second derivative with respect to p
    print(d2ℓdp2)  # >> -k/p**2 - (-k + n)/(1 - p)**2

    # d2ℓdp2 is negative given that k, p, n, 1-p are all non-negative
    # so ℓ is concave and the critical point is the maximum (not minimum or saddle)

    return ℓ, k, n  # just to check log-like numerically


if __name__ == "__main__":
    ℓ, k, n = be_mle()

    # checking log-likelihood numerically
    x = ℓ.subs({k: 2, n: 3, "p": 0.5})
    print(x)  # >> -2.07944154167984
