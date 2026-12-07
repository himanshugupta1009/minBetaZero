module AlphaZero

using Flux, CUDA
using POMDPs, POMDPTools, ParticleFilters
using Statistics, StatsBase, Distributions, Random
using ProgressMeter, Plots
using Distributed
using Dates

include("AZTrees/AZTrees.jl")
using .AZTrees
export GumbelSearch, GuidedTree

include("neural_network.jl")
using .NeuralNet
export NetworkParameters, ActorCritic, getloss, CGF, RMSNorm

export alphazero, AlphaZeroParams, select_action

# The navigation domain is also included into `Main` by az_params.jl, so the types and functions
# here are distinct objects from their `Main` counterparts and interoperate only by duck-typing.
# Type-annotating state_to_nn_input, get_human_goals or nn_input_to_state breaks that.
include("../../../alphazero_style_human_aware_navigation/src/ES_POMDP_Planner.jl")

@kwdef struct AlphaZeroParams
    # Data collection args
    max_steps           = 100
    n_iter              = 200
    steps_per_iter      = 50_000
    inference_batchsize = 32
    buff_cap            = 1_000_000
    n_agents            = 2 * inference_batchsize
    inference_T         = Float32
    segment_length      = 4

    # MCTS args
    tree_queries        = 10
    k_o                 = 5
    cscale              = 0.1
    cvisit              = 50
    m_acts_init         = 2
    # Caps distinct actions expanded at any single non-root node; typemax(Int) means no cap.
    max_actions_per_node = typemax(Int)
    # Whether get_sigma normalizes against the whole tree's Q-spread (true) or each node's own
    # local spread (false). A too-small spread is floored to 1.0 rather than dividing by zero.
    global_dq           = false
    # Action indices (into POMDPTools.ordered_actions(mdp)) exempt from reduce_root_actions!'s
    # elimination until each has individually received guaranteed_min_visits. Empty is a no-op.
    guaranteed_actions    = Int[]
    guaranteed_min_visits = 0
    # Wall-clock cap on a single select_action search. `nothing` runs to tree_queries.
    # Note this only bounds select_action; the MDPWorker/MDPAgent collection path is
    # bounded by tree_queries alone.
    mcts_time_limit     = Millisecond(500)

    # Training args
    batchsize           = 128
    lr                  = 3e-4
    value_scale         = 1.0
    lambda              = 0.0
    plot_training       = false
    # Unused by az_main; only callers that gate train_az! by a fixed n_batches read it.
    train_intensity     = 8
    # Buffer samples required before any training runs.
    warmup_steps        = 50_000
    # Fraction of newly-collected self-play units (one MDPAgent segment, or one caller-added
    # episode) routed to the validation buffer. Split at segment/episode level, not
    # per-transition, since transitions within a trajectory are correlated and would leak.
    validation_fraction = 0.1
    val_buff_cap        = 200_000
    # Once a training epoch (one full pass over `buffer`) fails to improve the combined
    # validation metric (see train_az_until_converged!) for this many consecutive epochs,
    # training for this az_main call stops and the best epoch's weights are kept.
    validation_patience = 3
    # Hard cap on epochs per az_main call regardless of validation_patience, so a noisy or
    # non-converging validation signal can't loop forever.
    max_epochs_per_iter = 12
    optimiser           = Flux.Optimisers.OptimiserChain(
        Flux.Optimisers.ClipNorm(1),
        Flux.Optimisers.ClipGrad(1),
        Flux.Optimisers.AdamW(; eta = lr, lambda = lambda * lr)
    )

    rng = Random.default_rng()
end

include("DataBuffer.jl")
include("MDPAgent.jl")
include("ACBatch.jl")
include("MDPWorker.jl")

function alphazero(params::AlphaZeroParams, mdp::MDP, actor_critic, info = Dict{Symbol, Any}())
    @assert Threads.nthreads() > 1 "Start Julia with multiple threads to use AlphaZero"

    buffer          = DataBuffer(mdp, params.buff_cap, params.batchsize, params.rng)
    val_buffer      = DataBuffer(mdp, params.val_buff_cap, params.batchsize, params.rng)
    history_channel = Channel{MDPHistory{statetype(mdp), Float32}}(Inf)
    worker          = MDPWorker(mdp, deepcopy(actor_critic), history_channel, params)
    #actor_critic    = gpu(actor_critic)

    info[:ac] = actor_critic

    az_main(params, actor_critic, info, buffer, val_buffer, history_channel, worker)
end

#=
Runs the full n_iter self-play sweep, splitting each collected unit between `buffer` and
`val_buffer`, then hands off to train_az_until_converged! for a validation-gated training phase.
Training is skipped entirely until `buffer` holds warmup_steps samples.

`optimiser` is accepted and returned so its Adam moment estimates persist across calls; pass the
returned value back in to avoid cold-starting Adam. If not supplied it is built against a
GPU-resident copy of actor_critic, since train_az! trains on GPU and Optimisers.jl matches state
to a model structurally (shapes/eltypes/device) rather than by array identity.
=#
function az_main(params, actor_critic, info, buffer, val_buffer, history_channel, worker, optimiser = nothing)
    (; n_iter, steps_per_iter, warmup_steps) = params

    optimiser = something(optimiser, Flux.setup(params.optimiser, gpu(actor_critic)))

    prog = Progress(n_iter)

    for itr in 1:n_iter
        worker_main(worker, steps_per_iter)
        process_histories!(history_channel, buffer, val_buffer, info, itr, params)
        next!(prog; showvalues = progressmeter_info(info, itr, params))
    end

    finish!(prog)

    if buffer.length >= warmup_steps && val_buffer.length > 0
        actor_critic, optimiser, epoch_info = train_az_until_converged!(actor_critic, buffer, val_buffer, params, info, optimiser)
        push!(get!(info, :epoch_info, typeof(epoch_info)[]), epoch_info)
        update_actor_critic!(worker, actor_critic)
    end

    return cpu(actor_critic), info, optimiser
end

function process_histories!(
        history_channel :: Channel,
        buffer          :: DataBuffer,
        val_buffer      :: DataBuffer,
        info            :: Dict,
        itr             :: Integer,
        params          :: AlphaZeroParams
    )

    (; steps_per_iter, validation_fraction, rng) = params

    while !isempty(history_channel)
        h = take!(history_channel)

        if h.trajectory_done
            push!(get!(info, :steps,          Int[]    ), steps_per_iter * itr)
            push!(get!(info, :returns,        Float64[]), h.episode_reward    )
            push!(get!(info, :episode_length, Int[]    ), h.steps             )
        end

        #state = nn_input_to_state(h.state, info[:input_config], info[:env])

        input_vecs = state_to_nn_input.(h.state, Ref(info[:env]), Ref(info[:input_config]))
        # Whole segment goes to one buffer; splitting within a segment would leak correlated
        # transitions across the train/validation boundary.
        target_buffer = rand(rng) < validation_fraction ? val_buffer : buffer
        to_buffer!(target_buffer, input_vecs, h.value_target, h.policy_target)
    end

    GC.gc(false) # clear the allocated states and histories

    return nothing
end

function progressmeter_info(info::Dict, itr::Integer, params::AlphaZeroParams; nshow=500)
    (; steps_per_iter) = params

    names  = String["Iteration", "Steps"]
    values = Any[itr, steps_per_iter * itr]

    if haskey(info, :steps) && length(info[:steps]) != 0
        returns = Iterators.take(Iterators.reverse(info[:returns]), nshow)
        mu, sigma = rounded_stats(returns)
        push!.((names, values), ("Mean return", "$mu ± $sigma"))

        ep_len = Iterators.take(Iterators.reverse(info[:episode_length]), nshow)
        mu, sigma = rounded_stats(ep_len)
        push!.((names, values), ("Episode length", "$mu ± $sigma"))
    end

    showvalues = [(name, string(value)) for (name, value) in zip(names, values)]

    return showvalues
end

function rounded_stats(x; sigdigits=1)
    if length(x) > 1
        mu    = Float64(mean(x))
        sigma = std(x; mean=mu)/sqrt(length(x))
        mu_digits = sigdigits + Base.hidigit(mu, 10) - Base.hidigit(sigma, 10)
        rounded_mu = round(mu; sigdigits = mu_digits)
        rounded_sigma = round(sigma; sigdigits)
    else
        rounded_mu = Float64(mean(x))
        rounded_sigma = NaN
    end

    return rounded_mu, rounded_sigma
end

function train_az!(
        actor_critic,
        buffer      :: DataBuffer,
        params      :: AlphaZeroParams,
        n_batches   :: Int,
        info        :: Dict,
        optimiser;
        debug       :: Bool = true
    )

    actor_critic    = gpu(actor_critic)
    # `optimiser` arrives already built and is reused as-is, which is how its Adam moment
    # estimates persist across calls; Optimisers.jl matches state to a model structurally, so
    # state built against an earlier gpu() copy applies to this call's fresh one.
    (; plot_training, value_scale) = params

    train_info = Dict(
        :policy_loss => Float32[],
        :policy_KL   => Float32[],
        :value_loss  => Float32[],
        :value_FVU   => Float32[]
    )
    push!(get!(info, :training, typeof(train_info)[]), train_info)

    Flux.trainmode!(actor_critic)

    for _ in 1:n_batches
        (; network_input, value_target, policy_target) = sample_minibatch(buffer)

        if debug
            @assert all(isfinite, network_input)
            @assert all(isfinite, value_target)
            @assert all(isfinite, policy_target)
        end

        h(x) = iszero(x) ? x : -x * log(x)
        policy_entropy = mean(sum(h, policy_target; dims=1))
        value_variance = var(value_target)

        grads = Flux.gradient(actor_critic) do actor_critic
            losses = getloss(actor_critic, network_input; value_target, policy_target)
            (; policy_loss, value_loss, value_mse) = losses

            Flux.Zygote.ignore_derivatives() do
                push!(train_info[:policy_loss], policy_loss          )
                push!(train_info[:policy_KL]  , policy_loss - policy_entropy )
                push!(train_info[:value_loss] , value_loss           )
                push!(train_info[:value_FVU]  , value_mse / value_variance)
                return nothing
            end

            value_scale = eltype(value_loss)(value_scale)
            total_loss  = policy_loss + value_scale * value_loss

            return total_loss
        end

        Flux.update!(optimiser, actor_critic, grads[1])
    end

    Flux.testmode!(actor_critic)
    actor_critic    = cpu(actor_critic)

    plot_training && plot_train_info(train_info)

    # Training happens on a local GPU copy, and ActorCritic is an immutable struct, so the
    # caller's model is untouched -- the trained weights and the optimiser state reach the caller
    # only through these return values.
    return actor_critic, optimiser
end

#=
Mean policy/value loss over a held-out buffer, with no gradients and the model in eval mode so
Dropout is inactive. Walks the whole buffer in `batchsize` chunks (rather than drawing one
sampled minibatch) so the estimate covers every held-out sample.
=#
function validate_az(actor_critic, buffer::DataBuffer, params::AlphaZeroParams)
    (; batchsize) = params
    n = buffer.length
    @assert n > 0 "validate_az: empty validation buffer"

    actor_critic = gpu(actor_critic)
    Flux.testmode!(actor_critic)

    total_policy_loss = 0.0
    total_value_loss  = 0.0

    for lo in 1:batchsize:n
        idx = lo:min(lo + batchsize - 1, n)
        network_input = gpu(select_last_dim(buffer.batch.network_input, idx))
        value_target  = gpu(select_last_dim(buffer.batch.value_target , idx))
        policy_target = gpu(select_last_dim(buffer.batch.policy_target, idx))

        losses = getloss(actor_critic, network_input; value_target, policy_target)
        total_policy_loss += Float64(losses.policy_loss) * length(idx)
        total_value_loss  += Float64(losses.value_loss ) * length(idx)
    end

    return (policy_loss = total_policy_loss / n, value_loss = total_value_loss / n)
end

#=
Runs full passes ("epochs") over `buffer`, validating after each, and stops once the combined
validation score has not improved for `validation_patience` epochs or `max_epochs_per_iter` is
reached. Returns the BEST epoch's weights and optimiser state, not the last.

An epoch's score is min(log(policy_loss_0/policy_loss), log(value_loss_0/value_loss)) against
this call's starting validation losses: taking the worse of the two relative improvements makes
the two losses comparable despite different units and requires both networks to beat their
baseline. The untrained baseline scores 0 and is itself a candidate, so when no epoch beats it
the model is returned unchanged and `best_epoch` is 0.
=#
function train_az_until_converged!(actor_critic, buffer, val_buffer, params, info, optimiser)
    (; batchsize, validation_patience, max_epochs_per_iter) = params

    policy_loss_0, value_loss_0 = validate_az(actor_critic, val_buffer, params)

    best_combined  = 0.0 # the baseline (no training this call) is itself a valid "best epoch"
    best_ac        = cpu(deepcopy(actor_critic))
    best_optimiser = deepcopy(optimiser)
    best_epoch     = 0
    epochs_since_improvement = 0
    epoch_log = NamedTuple[]

    for epoch in 1:max_epochs_per_iter
        n_batches = max(1, buffer.length ÷ batchsize)
        actor_critic, optimiser = train_az!(actor_critic, buffer, params, n_batches, info, optimiser)

        policy_loss, value_loss = validate_az(actor_critic, val_buffer, params)
        combined = min(log(policy_loss_0 / policy_loss), log(value_loss_0 / value_loss))
        push!(epoch_log, (; epoch, policy_loss, value_loss, combined))

        if combined > best_combined
            best_combined  = combined
            best_ac        = cpu(deepcopy(actor_critic))
            best_optimiser = deepcopy(optimiser)
            best_epoch     = epoch
            epochs_since_improvement = 0
        else
            epochs_since_improvement += 1
        end

        epochs_since_improvement >= validation_patience && break
    end

    return best_ac, best_optimiser, (; best_epoch, policy_loss_0, value_loss_0, epochs=epoch_log)
end

function plot_train_info(train_info)
    plotargs = (; label=false)
    plot(
        plot(train_info[:value_loss] ; ylabel="Value Loss", plotargs...),
        plot(train_info[:policy_loss]; ylabel="Policy Loss", plotargs...),
        plot(train_info[:value_FVU]  ; ylabel="FVU", plotargs...),
        plot(train_info[:policy_KL]  ; ylabel="Policy KL", plotargs...)
        ;
        layout=(2,2),
        size=(900,600)
    ) |> display
    return nothing
end

function isdone(planner::GumbelSearch)
    return planner.tree.Nh[1] >= planner.tree_queries
end

function select_action(
    actor_critic,
    state,
    mdp,
    env,
    input_config,
    params;
    n_mcts_steps::Int = params.tree_queries,
    deterministic::Bool = true,
    rng::AbstractRNG = Random.default_rng(),
    dt = params.mcts_time_limit,
    debug::Bool = false,
    goal_beliefs = nothing
)
    # 1. Initialize tree search with current state
    mcts = GumbelSearch(mdp;
        tree_queries = n_mcts_steps,
        m_acts_init = params.m_acts_init,
        k_o = params.k_o,
        cscale = params.cscale,
        cvisit = params.cvisit,
        max_actions_per_node = params.max_actions_per_node,
        global_dq = params.global_dq,
        guaranteed_actions = params.guaranteed_actions,
        guaranteed_min_visits = params.guaranteed_min_visits,
        rng = rng
    )
    insert_root!(mcts, state)

    start = now()
    # 2. Run tree search loop
    while !isdone(mcts) && (isnothing(dt) || now() - start < dt)
        # Forward pass: expand tree
        s_query = mcts_forward!(mcts)

        # Neural network inference
        nn_input = state_to_nn_input(s_query, env, input_config, goal_beliefs)
        value, policy_logits = actor_critic(reshape(nn_input, :, 1); logits=true)

        # Backward pass: update tree
        mcts_backward!(mcts, value[1], policy_logits[:, 1])
    end

    # depth = depth(mcts.tree)
    if debug
        @info "MCTS completed in $(now() - start) with $(mcts.tree.s_counter) states explored."
        @info "Root visit count: $(mcts.tree.Nh[1]), Q-value range: [$(mcts.tree.qmin), $(mcts.tree.qmax)]"
        @info "Tree depth: ", AZTrees.depth(mcts.tree)
    end
    tree_result = debug ? mcts : nothing
    # 3. Select action based on search results
    if deterministic
        a, _ = AZTrees.select_best_action(mcts)
        return a, tree_result
    else
        # Sample from improved policy
        policy, _ = AZTrees.get_improved_policy(mcts, 1)
        a_idx = Distributions.sample(rng, 1:length(policy), Weights(policy))
        a = mcts.ordered_actions[a_idx]
        return a, tree_result
    end
end

end
