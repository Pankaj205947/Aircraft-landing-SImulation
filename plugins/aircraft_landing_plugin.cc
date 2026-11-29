#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/common/common.hh>
#include <ignition/math/Vector3.hh>
#include <ignition/math/Pose3.hh>
#include <cmath>
#include <algorithm>
#include <functional>
#include <iostream>

// Pitch convention (Gazebo / REP-103, X forward, Y left, Z up):
//   +pitch = NOSE DOWN,  -pitch = NOSE UP.
// The Python dataset generator uses the same convention.

namespace gazebo
{
  class AircraftLandingPlugin : public ModelPlugin
  {
    private: physics::ModelPtr model;
    private: event::ConnectionPtr updateConnection;

    // -------------------------------------------------------------
    // Flight path parameters
    // -------------------------------------------------------------
    private: double glideAngleDeg   = 3.0;      // ILS glideslope angle
    private: double startDistance   = -3000.0;  // start 3 km before the threshold
    private: double approachSpeed   = 72.0;     // horizontal speed, m/s (~140 kts)
    private: double glideInterceptX = 300.0;    // X where the glideslope would meet the runway
                                                // -> threshold crossing height ~15.7 m (51 ft)
    private: double flareStartX     = 100.0;    // flare initiation (~10.5 m / 34 ft above runway)
    private: double touchdownX      = 400.0;    // touchdown at the aiming point
    private: double touchdownSink   = 0.6;      // sink rate at main-wheel contact, m/s
    private: double rolloutLength   = 1500.0;   // rollout distance to full stop, m
    private: double noseSettleDist  = 150.0;    // distance over which the nose lowers after touchdown

    // The model origin sits 3.0 m above the asphalt surface (runway surface Z = 0.03 m),
    // so Z values below are origin heights, NOT height above the runway.
    private: double wheelHeightZ    = 3.03;
    private: double runwayZ         = 0.03;

    // Body attitude. On a -3 deg flight path an airliner flies ~2.5 deg NOSE UP (angle of attack
    // ~5.5 deg), and rotates to ~5 deg nose up for touchdown. Negative = nose up (Gazebo).
    private: double pitchApproach   = -2.5 * M_PI / 180.0;
    private: double pitchFlare      = -5.0 * M_PI / 180.0;

    // -------------------------------------------------------------
    // State
    // -------------------------------------------------------------
    private: double currentX     = 0.0;
    private: double currentY     = 0.0;
    private: double currentZ     = 0.0;
    private: double currentPitch = 0.0;
    private: double currentSpeed = 0.0;   // horizontal speed
    private: double currentVz    = 0.0;   // vertical speed, m/s
    private: int    phase        = 1;     // 1 approach, 2 flare, 3 rollout, 4 stopped
    private: double rollTime     = 0.0;
    private: double rollStartX   = 0.0;
    private: bool   firstUpdate  = true;
    private: int    lastAnnouncedPhase = -1;
    private: common::Time lastSimTime;

    // -------------------------------------------------------------
    // Helpers
    // -------------------------------------------------------------
    private: double GammaRad() const { return glideAngleDeg * M_PI / 180.0; }

    // Glideslope height (model-origin Z) at a given X
    private: double GlideZ(double x) const
    {
      return (glideInterceptX - x) * std::tan(GammaRad()) + wheelHeightZ;
    }

    // Cubic-Hermite flare. Returns Z, vertical speed (m/s) and normalised progress u.
    // Start (X = flareStartX): on the glideslope with the glideslope slope.
    // End   (X = touchdownX) : on the wheels (Z = wheelHeightZ) with sink = touchdownSink.
    // Because the glideslope meets the ground BEFORE touchdownX, the average slope over the
    // flare is smaller than the entry slope, so the sink rate decreases monotonically.
    private: void FlareProfile(double x, double &z, double &vz, double &u) const
    {
      const double tanG = std::tan(GammaRad());
      const double D    = touchdownX - flareStartX;
      u = std::min(1.0, std::max(0.0, (x - flareStartX) / D));

      const double z0  = GlideZ(flareStartX);
      const double z1  = wheelHeightZ;
      const double zp0 = -tanG * D;                              // dz/du at u=0
      const double zp1 = -(touchdownSink / approachSpeed) * D;   // dz/du at u=1

      const double u2 = u * u, u3 = u2 * u;
      const double h0 = 2.0*u3 - 3.0*u2 + 1.0;
      const double h1 = -2.0*u3 + 3.0*u2;
      const double h2 = u3 - 2.0*u2 + u;
      const double h3 = u3 - u2;
      z = std::max(z0*h0 + z1*h1 + zp0*h2 + zp1*h3, wheelHeightZ);

      const double d0 = 6.0*u2 - 6.0*u;
      const double d1 = -6.0*u2 + 6.0*u;
      const double d2 = 3.0*u2 - 4.0*u + 1.0;
      const double d3 = 3.0*u2 - 2.0*u;
      const double dzdx = (z0*d0 + z1*d1 + zp0*d2 + zp1*d3) / D;   // slope along X
      vz = dzdx * approachSpeed;                                    // m/s
    }

    private: void Announce(int p)
    {
      if (lastAnnouncedPhase == p) return;
      lastAnnouncedPhase = p;
      switch (p)
      {
        case 1: std::cout << "[Phase 1] Approach: descending on the 3 deg glideslope..." << std::endl; break;
        case 2: std::cout << "[Phase 2] Flare initiated at X = " << currentX << " m." << std::endl; break;
        case 3: std::cout << "[Phase 3] Touchdown! Rollout with braking on the centerline..." << std::endl; break;
        case 4:
          std::cout << "\n========================================================" << std::endl;
          std::cout << "[Phase 4] LANDING COMPLETE. Aircraft stopped at X = " << currentX << " m." << std::endl;
          std::cout << "========================================================\n" << std::endl;
          break;
      }
    }

    public: void Load(physics::ModelPtr _parent, sdf::ElementPtr _sdf) override
    {
      this->model = _parent;

      if (_sdf->HasElement("start_distance"))
        this->startDistance = _sdf->Get<double>("start_distance");
      if (_sdf->HasElement("approach_speed"))
        this->approachSpeed = _sdf->Get<double>("approach_speed");
      if (_sdf->HasElement("glide_intercept_x"))
        this->glideInterceptX = _sdf->Get<double>("glide_intercept_x");
      if (_sdf->HasElement("flare_start_x"))
        this->flareStartX = _sdf->Get<double>("flare_start_x");
      if (_sdf->HasElement("touchdown_sink"))
        this->touchdownSink = _sdf->Get<double>("touchdown_sink");
      if (_sdf->HasElement("pitch_approach_deg"))
        this->pitchApproach = _sdf->Get<double>("pitch_approach_deg") * M_PI / 180.0;
      if (_sdf->HasElement("pitch_flare_deg"))
        this->pitchFlare = _sdf->Get<double>("pitch_flare_deg") * M_PI / 180.0;

      // The plugin drives the pose kinematically, so keep the physics engine from
      // applying gravity to a non-static model.
      this->model->SetGravityMode(false);

      this->ResetFlight();

      std::cout << "\n========================================================" << std::endl;
      std::cout << "[AircraftLandingPlugin] 3 km approach, flare, touchdown and rollout" << std::endl;
      std::cout << "  Start:      X = " << startDistance << " m, height above runway = "
                << (currentZ - wheelHeightZ) << " m (" << (currentZ - wheelHeightZ) * 3.28084 << " ft)" << std::endl;
      std::cout << "  Speed:      " << approachSpeed << " m/s (" << approachSpeed * 1.94384 << " kts)" << std::endl;
      std::cout << "  Threshold:  X = 0 m, height above runway = "
                << (GlideZ(0.0) - wheelHeightZ) << " m (" << (GlideZ(0.0) - wheelHeightZ) * 3.28084 << " ft)" << std::endl;
      std::cout << "  Flare:      X = " << flareStartX << " m, height above runway = "
                << (GlideZ(flareStartX) - wheelHeightZ) << " m (" << (GlideZ(flareStartX) - wheelHeightZ) * 3.28084 << " ft)" << std::endl;
      std::cout << "  Touchdown:  X = " << touchdownX << " m, sink = " << touchdownSink << " m/s" << std::endl;
      std::cout << "  Full stop:  X = " << (touchdownX + rolloutLength) << " m after "
                << (2.0 * rolloutLength / approachSpeed) << " s of rollout" << std::endl;
      std::cout << "========================================================\n" << std::endl;

      this->updateConnection = event::Events::ConnectWorldUpdateBegin(
          std::bind(&AircraftLandingPlugin::OnUpdate, this, std::placeholders::_1));
    }

    private: void ResetFlight()
    {
      currentX     = startDistance;
      currentY     = 0.0;
      currentZ     = GlideZ(currentX);
      currentPitch = pitchApproach;              // nose up on the glideslope (- = up)
      currentSpeed = approachSpeed;
      currentVz    = -approachSpeed * std::tan(GammaRad());
      phase        = 1;
      rollTime     = 0.0;
      rollStartX   = 0.0;
      firstUpdate  = true;
      lastAnnouncedPhase = 0;

      model->SetWorldPose(ignition::math::Pose3d(currentX, currentY, currentZ, 0.0, currentPitch, 0.0));
      model->SetLinearVel(ignition::math::Vector3d(currentSpeed, 0.0, currentVz));
    }

    public: void OnUpdate(const common::UpdateInfo &_info)
    {
      // First call only records the time stamp.
      if (firstUpdate)
      {
        lastSimTime = _info.simTime;
        firstUpdate = false;
        return;
      }

      double dt = (_info.simTime - lastSimTime).Double();
      lastSimTime = _info.simTime;
      if (dt <= 0.0 || dt > 0.5)      // paused, reset or time jump
        return;

      // Phase 4: parked
      if (phase == 4)
      {
        model->SetWorldPose(ignition::math::Pose3d(currentX, currentY, wheelHeightZ, 0.0, 0.0, 0.0));
        model->SetLinearVel(ignition::math::Vector3d(0.0, 0.0, 0.0));
        return;
      }

      const double tanG = std::tan(GammaRad());

      // Select phase from position (until the rollout starts)
      if (phase < 3)
      {
        if (currentX < flareStartX)       phase = 1;
        else if (currentX < touchdownX)   phase = 2;
        else { phase = 3; rollTime = 0.0; rollStartX = currentX; }
      }
      Announce(phase);

      if (phase == 1)
      {
        // Glideslope approach: constant horizontal speed, constant sink
        currentX    += approachSpeed * dt;
        currentZ     = GlideZ(currentX);          // Z computed from the UPDATED X
        currentSpeed = approachSpeed;
        currentVz    = -approachSpeed * tanG;
        currentPitch = pitchApproach;
      }
      else if (phase == 2)
      {
        currentX    += approachSpeed * dt;
        currentSpeed = approachSpeed;
        double u = 0.0;
        FlareProfile(currentX, currentZ, currentVz, u);
        // approach attitude (2.5 deg nose up) -> touchdown attitude (5 deg nose up)
        currentPitch = pitchApproach * (1.0 - u) + pitchFlare * u;
        if (currentX >= touchdownX)
        {
          // Wheel contact happened inside this step at exactly touchdownX: the step ends on the
          // ground, so it is already a rollout step (no residual sink rate).
          phase      = 3;
          rollStartX = touchdownX;
          rollTime   = (currentX - touchdownX) / approachSpeed - dt;   // rollout below adds dt
          Announce(phase);
        }
      }
      if (phase == 3)  // rollout
      {
        // Time-based cosine braking: speed reaches exactly 0 after T seconds,
        // and the distance covered is exactly rolloutLength.
        const double T   = 2.0 * rolloutLength / approachSpeed;
        rollTime        += dt;
        const double tau = std::min(1.0, rollTime / T);

        currentSpeed = 0.5 * approachSpeed * (1.0 + std::cos(M_PI * tau));
        currentX     = rollStartX + rolloutLength * (tau + std::sin(M_PI * tau) / M_PI);
        currentZ     = wheelHeightZ;
        currentVz    = 0.0;

        const double noseDrop = std::min(1.0, std::max(0.0, (currentX - rollStartX) / noseSettleDist));
        currentPitch = pitchFlare * (1.0 - noseDrop);

        if (tau >= 1.0)
        {
          phase        = 4;
          currentSpeed = 0.0;
          currentPitch = 0.0;
          Announce(4);
        }
      }

      model->SetWorldPose(ignition::math::Pose3d(currentX, currentY, currentZ, 0.0, currentPitch, 0.0));
      model->SetLinearVel(ignition::math::Vector3d(currentSpeed, 0.0, currentVz));
    }
  };

  GZ_REGISTER_MODEL_PLUGIN(AircraftLandingPlugin)
}
