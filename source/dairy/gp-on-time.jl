# Gaussian process on time for one series, used by gdt-var-tuned-order.jl.
# The kernel is a squared exponential for the slow movement plus an exponential (Ornstein-Uhlenbeck)
# kernel for the fast movement plus noise. Its parameters are fitted by maximum marginal likelihood
# (BFGS on their logs). Every evaluation of the likelihood does the same arithmetic in the same order as
# the first version of this file, which built each matrix anew, so the forecasts are the same to the last
# bit.



# BFGS with a backtracking line search on f(θ) = (value, gradient), with θ kept in [-8, 8].
function minimise(f, θ; iterations = 200)

        value, g = f(θ); H = Matrix(1.0I, length(θ), length(θ))
        for _ in 1:iterations
                d = -H*g; dot(g, d) >= 0 && (H = Matrix(1.0I, length(θ), length(θ)); d = -g)
                step = 1.0; θ_new, value_new, g_new = θ, value, g
                while step > 1e-10
                        θ_new = clamp.(θ + step*d, -8, 8); value_new, g_new = f(θ_new)
                        value_new <= value + 1e-4*dot(g, θ_new - θ) && break
                        step /= 2
                end
                step <= 1e-10 && break
                s, y = θ_new - θ, g_new - g
                dot(s, y) > 1e-12 && (ρ = 1/dot(s, y); H = (I - ρ*s*y')*H*(I - ρ*y*s') + ρ*s*s')
                improvement = value - value_new
                θ, value, g = θ_new, value_new, g_new
                (improvement < 1e-9 || norm(g) < 1e-6) && break

        end

        return θ
end



# Squared exponential, exponential and noise kernels at the time differences Δ, with parameters
# θ = log(s_se, ℓ_se, s_ou, ℓ_ou, s_n). Fills K_se, K_ou and K = K_se + K_ou + (s_n² + 1e-8) I from their
# upper triangles, as all are symmetric, and returns the parameters.
function kernels!(K_se, K_ou, K, θ, Δ², distance)

        s_se², ℓ_se, s_ou², ℓ_ou, s_n² = exp(2θ[1]), exp(θ[2]), exp(2θ[3]), exp(θ[4]), exp(2θ[5])
        ℓ_se² = ℓ_se^2
        @inbounds for j in axes(K, 2), i in 1:j
                K_se[i, j] = K_se[j, i] = s_se² * exp(-0.5 * Δ²[i, j] / ℓ_se²)
                K_ou[i, j] = K_ou[j, i] = s_ou² * exp(-distance[i, j] / ℓ_ou)
                K[i, j] = K[j, i] = K_se[i, j] + K_ou[i, j]
        end
        @inbounds for i in axes(K, 1); K[i, i] = K[i, i] + s_n² + 1e-8; end

        return s_se², ℓ_se, s_ou², ℓ_ou, s_n²
end

# Negative log marginal likelihood of the columns of Y (independent, one covariance K) and its gradient
# in θ, which is -tr(W D)/2 for the derivative D of K in each parameter. Inf when K is not positive
# definite. K_se, K_ou, K, W and product are written over, K by its factorization and then its inverse.
function negative_likelihood!(K_se, K_ou, K, W, product, θ, Y, Δ², distance)

        s_se², ℓ_se, s_ou², ℓ_ou, s_n² = kernels!(K_se, K_ou, K, θ, Δ², distance)
        C = cholesky!(Symmetric(K); check = false)
        issuccess(C) || return Inf, zeros(length(θ))
        A = C \ Y; m = size(Y, 2)
        value = 0.5*sum(Y .* A) + m*sum(log, diag(C.U)) + 0.5*length(Y)*log(2π)
        mul!(W, A, A'); W .-= m .* LinearAlgebra.inv!(C)
        gradient = zeros(5)
        product .= W .* (2 .* K_se); gradient[1] = -0.5*sum(product)
        product .= W .* (K_se .* Δ² ./ ℓ_se^2); gradient[2] = -0.5*sum(product)
        product .= W .* (2 .* K_ou); gradient[3] = -0.5*sum(product)
        product .= W .* (K_ou .* distance ./ ℓ_ou); gradient[4] = -0.5*sum(product)
        product .= W .* 0.0; for i in axes(K, 1); product[i, i] = W[i, i] * (2s_n²); end; gradient[5] = -0.5*sum(product)

        return value, gradient
end



# Mean and variance of the GP on time forecast of the series y at every horizon of lengths (in
# periods after the last value of y). Time is in years (24 auctions for GDT) and y is standardised.
function gp_on_time(y, lengths, per_year = 24)

        o = length(y); t = collect(1:o)/per_year; μ_y, σ_y = mean(y), std(y); Y = reshape((y .- μ_y)/σ_y, :, 1)
        Δ = t .- t'; Δ² = Δ.^2; distance = abs.(Δ)

        # Matrices that every evaluation of the likelihood writes over, so that none is allocated again.
        K_se, K_ou, K, W, product = zeros(o, o), zeros(o, o), zeros(o, o), zeros(o, o), zeros(o, o)
        θ = minimise(θ -> negative_likelihood!(K_se, K_ou, K, W, product, θ, Y, Δ², distance), log.([1.0, 2.0, 0.7, 0.5, 0.1]))

        s_se², ℓ_se, s_ou², ℓ_ou, s_n² = kernels!(K_se, K_ou, K, θ, Δ², distance)
        C = cholesky!(Symmetric(K)); A = C \ Y[:, 1]
        out = Dict{Int, Tuple{Float64, Float64}}()
        for L in lengths
                s = (o + L)/per_year
                k = s_se² .* exp.(-0.5 .* (t .- s).^2 ./ ℓ_se^2) + s_ou² .* exp.(-abs.(t .- s) ./ ℓ_ou)
                μ = μ_y + σ_y*dot(k, A); σ² = σ_y^2*(s_se² + s_ou² + s_n² - dot(k, C \ k))
                out[L] = (μ, σ²)
        end

        return out
end
