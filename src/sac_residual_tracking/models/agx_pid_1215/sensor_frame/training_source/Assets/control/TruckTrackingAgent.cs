using System;
using AGXUnity;
using AGXUnity.Utils;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using AgxBody = AGXUnity.RigidBody;

// ML-Agents transports physical commands and rear-axle telemetry. The Python trainer
// owns the delayed PID, TCM history, reward, and SAC action, as in rrl_car.
public sealed class TruckTrackingAgent : Agent
{
    public TruckPhysicsController Truck;
    public Transform RearAxle;
    public Simulation Dynamics;
    public LineRenderer[] Routes;
    public ContactMaterial GroundContact;

    public const float PhysicsStep = 0.01f;
    public const int StepsPerCommand = 5;
    private Academy academy;
    private AgxBody[] bodies;
    private Pose[] initialPose;
    private double[] initialMass;
    private Vector2 initialFriction;
    private Vector3 origin, forward, left;
    private int steps, resetNumber;
    private float steeringTarget, actuatorSteer, speedTarget, tau, innerIntegral, explorationNoise;
    private float[] steeringQueue = new float[StepsPerCommand];
    private int steeringHead, lagSteps;
    private double episodeStart;
    private float steeringNoise;
    private System.Random noise;
    private bool connected;

    private void Start()
    {
        academy = Academy.Instance;
        connected = academy.IsCommunicatorOn;
        if (!connected) {
            Truck.KeyboardInput = true;
            Dynamics.TimeStep = PhysicsStep;
            Time.fixedDeltaTime = PhysicsStep;
            return;
        }
        academy.AutomaticSteppingEnabled = false;
        Dynamics.AutoSteppingMode = Simulation.AutoSteppingModes.Disabled;
        Dynamics.TimeStep = PhysicsStep;
        if (Truck.GetInitialized<TruckPhysicsController>() == null || Truck.PowerLine == null)
            throw new InvalidOperationException("Truck AGX drivetrain did not initialize.");
        bodies = Truck.GetComponentsInChildren<AgxBody>();
        initialPose = new Pose[bodies.Length];
        initialMass = new double[bodies.Length];
        double nominalMassKg = 0;
        for (int i = 0; i < bodies.Length; i++) {
            bodies[i].GetInitialized<AgxBody>();
            initialPose[i] = new Pose(bodies[i].transform.position, bodies[i].transform.rotation);
            initialMass[i] = bodies[i].Native.getMassProperties().getMass();
            nominalMassKg += initialMass[i];
        }
        Debug.Log($"Truck tracking nominal mass: {nominalMassKg:F6} kg ({bodies.Length} rigid bodies)");
        initialFriction = GroundContact.FrictionCoefficients;
        origin = RearAxle.position;
        forward = Planar(RearAxle.forward);
        left = Vector3.Cross(forward, Vector3.up);
        Truck.BeforeApplyControls += SupplyControls;
        Dynamics.StepCallbacks.PostStepForward += AfterPhysics;
    }

    private void Update()
    {
        if (!connected || bodies == null)
            return;
        for (int i = 0; i < StepsPerCommand && connected; i++)
            Dynamics.DoStep();
    }

    private void AfterPhysics()
    {
        if (++steps < StepsPerCommand)
            return;
        steps = 0;
        RequestDecision();
        academy.EnvironmentStep();
    }

    public override void OnEpisodeBegin()
    {
        if (!connected || bodies == null)
            return;
        var settings = academy.EnvironmentParameters;
        resetNumber++;
        episodeStart = Dynamics.Native.getTimeStamp();
        float massScale = settings.GetWithDefault("mass_scale", 1);
        double episodeMassKg = 0;
        for (int i = 0; i < bodies.Length; i++) {
            var body = bodies[i];
            body.transform.SetPositionAndRotation(initialPose[i].position, initialPose[i].rotation);
            body.SyncNativeTransform();
            body.LinearVelocity = Vector3.zero;
            body.AngularVelocity = Vector3.zero;
            var mass = body.Native.getMassProperties();
            mass.setMass(initialMass[i] * massScale);
            episodeMassKg += mass.getMass();
        }
        Debug.Log($"Truck tracking episode {resetNumber} mass: {episodeMassKg:F6} kg (scale {massScale:F6})");
        GroundContact.FrictionCoefficients = initialFriction * settings.GetWithDefault("friction_scale", 1);
        Truck.ResetTrackingControls();
        steeringTarget = actuatorSteer = speedTarget = innerIntegral = 0;
        steeringHead = 0;
        steeringNoise = 0;
        Array.Clear(steeringQueue, 0, steeringQueue.Length);
        tau = settings.GetWithDefault("steer_tau", 0);
        float lag = settings.GetWithDefault("steer_lag", 0);
        lagSteps = Mathf.Clamp(Mathf.RoundToInt(lag / PhysicsStep), 0, steeringQueue.Length - 1);
        explorationNoise = settings.GetWithDefault("steer_noise", 0);
        noise = new System.Random((int)settings.GetWithDefault("noise_seed", 17));
        int route = (int)settings.GetWithDefault("route", 1);
        float offset = settings.GetWithDefault("lateral_offset", 0);
        for (int i = 0; i < Routes.Length; i++) {
            Routes[i].enabled = i == route - 1;
            Routes[i].transform.position = -left * offset;
        }
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        steeringTarget = Mathf.Clamp(actions.ContinuousActions[0], -1, 1) * 0.4f;
        speedTarget = Mathf.Clamp01(actions.ContinuousActions[1]) * 1.5f;
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        Vector3 displacement = RearAxle.position - origin;
        Vector3 direction = Planar(RearAxle.forward);
        Vector3 velocity = AxleVelocity();
        Vector3 angular = NativeAngular();
        sensor.AddObservation(Vector3.Dot(displacement, forward));
        sensor.AddObservation(Vector3.Dot(displacement, left));
        sensor.AddObservation(Mathf.Atan2(Vector3.Dot(direction, left), Vector3.Dot(direction, forward)));
        sensor.AddObservation(Vector3.Dot(velocity, direction));
        sensor.AddObservation(Vector3.Dot(velocity, Vector3.Cross(direction, Vector3.up)));
        sensor.AddObservation(-angular.y);
        sensor.AddObservation(MeasuredSteering());
        sensor.AddObservation(steeringTarget);
        sensor.AddObservation(resetNumber);
        sensor.AddObservation((float)(Dynamics.Native.getTimeStamp() - episodeStart));
    }

    private void SupplyControls()
    {
        steeringQueue[steeringHead] = steeringTarget;
        float target = steeringQueue[(steeringHead - lagSteps + steeringQueue.Length) % steeringQueue.Length];
        steeringHead = (steeringHead + 1) % steeringQueue.Length;
        if (tau > 0) {
            float desired = Mathf.Lerp(actuatorSteer, target, 1 - Mathf.Exp(-PhysicsStep / tau));
            actuatorSteer = Mathf.MoveTowards(actuatorSteer, desired, 1.5f * PhysicsStep);
        } else {
            actuatorSteer = target;
        }
        if (explorationNoise > 0) {
            float persistence = Mathf.Exp(-PhysicsStep / 0.1f);
            float sample = Mathf.Sqrt(-2 * Mathf.Log((float)(1 - noise.NextDouble()))) *
                Mathf.Cos(2 * Mathf.PI * (float)noise.NextDouble());
            steeringNoise = persistence * steeringNoise +
                explorationNoise * Mathf.Sqrt(1 - persistence * persistence) * sample;
        }
        Truck.Steer = -Mathf.Clamp(actuatorSteer + steeringNoise, -0.4f, 0.4f) / (Truck.MaxSteeringDegrees * Mathf.Deg2Rad);
        float error = speedTarget - Vector3.Dot(AxleVelocity(), Planar(RearAxle.forward));
        // The AGX drivetrain takes a shaft speed fraction. Keep the m/s controller interface.
        float maxSpeed = Truck.MaxEngineRPM / 60 * 2 * Mathf.PI * Truck.TireRadius / (9.42f * 3.21f);
        innerIntegral = Mathf.Clamp(innerIntegral + 0.6f * error * PhysicsStep, -0.3f, 0.3f);
        Truck.Drive = speedTarget > 0.001f ? Mathf.Clamp(speedTarget / maxSpeed + 0.8f * error + innerIntegral, 0.001f, 1) : 0;
        Truck.Brake = Truck.Drive == 0;
    }

    private float MeasuredSteering()
    {
        if (Truck.PowerLine == null)
            return 0;
        float a = Mathf.Tan(Truck.SteeringHinges[0].GetCurrentAngle());
        float b = Mathf.Tan(Truck.SteeringHinges[1].GetCurrentAngle());
        return Mathf.Abs(a + b) < 1e-7f ? 0 : Mathf.Atan(2 * a * b / (a + b));
    }

    private Vector3 NativeAngular() => Truck.Chassis.Native == null ? Vector3.zero :
        -Truck.Chassis.Native.getAngularVelocity().ToHandedVector3();

    private Vector3 AxleVelocity()
    {
        var native = Truck.Chassis.Native;
        if (native == null)
            return Vector3.zero;
        return native.getModelVelocity(RearAxle.localPosition.ToHandedVec3()).ToHandedVector3();
    }

    private static Vector3 Planar(Vector3 value) => new Vector3(value.x, 0, value.z).normalized;

    protected override void OnDisable()
    {
        if (connected && Dynamics != null) {
            Truck.BeforeApplyControls -= SupplyControls;
            Dynamics.StepCallbacks.PostStepForward -= AfterPhysics;
        }
        connected = false;
        base.OnDisable();
    }
}
