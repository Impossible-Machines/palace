// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef PALACE_MODELS_LUMPED_PORT_OPERATOR_HPP
#define PALACE_MODELS_LUMPED_PORT_OPERATOR_HPP

#include <complex>
#include <map>
#include <memory>
#include <vector>
#include <mfem.hpp>
#include "fem/lumpedelement.hpp"
#include "fem/output_functionals.hpp"

namespace palace
{

class GridFunction;
class IoData;
class MaterialOperator;
class Units;
class MaterialPropertyCoefficient;
class SumVectorCoefficient;

namespace config
{

struct LumpedPortData;

}  // namespace config

//
// Helper class for lumped ports in a model.
//
class LumpedPortData
{
  friend class LumpedPortOperator;

public:
  // Reference to material property data (not owned).
  const MaterialOperator &mat_op;

  // To accommodate multielement lumped ports, a port may be made up of elements with
  // different attributes and directions which add in parallel.
  std::vector<std::unique_ptr<LumpedElementData>> elems;

  // Lumped port properties.
  double R, L, C;
  int excitation;
  std::complex<double> excitation_weight;  // local patch: ExcitationWeight (default 1)
  bool active;
  bool include_in_synthesis;

protected:
  // Linear forms for postprocessing integrated quantities on the port.
  mutable std::unique_ptr<mfem::LinearForm> s, v;

  // libCEED surface functionals for port power, voltage, and S-parameter computation,
  // replacing host boundary LinearForm paths when supported.
  mutable std::unique_ptr<SurfaceFunctional> power_func, v_func;

  void InitializeLinearForms(mfem::ParFiniteElementSpace &nd_fespace) const;

  // Floquet wave vector (FloquetWaveVector != 0): Palace solves for the periodic part
  // E_p = E exp(+i k.x), so a port mode m(x) is excited as m exp(+i k.(x - x0)) and the
  // voltage is extracted with m exp(-i k.(x - x0)), x0 the port centre. Phase-weighted
  // voltage forms (cos, sin) are cached for the frequency they were assembled at.
  mutable std::unique_ptr<mfem::LinearForm> vf_c, vf_s;
  mutable double vf_omega = -1.0;
  mfem::Vector port_center;
  SurfaceModeCoefficient GetModeCoefficient(const LumpedElementData &elem,
                                            double coeff) const;

public:
  LumpedPortData(const config::LumpedPortData &data, const MaterialOperator &mat_op,
                 const mfem::ParMesh &mesh);

  double GetToSquare(const LumpedElementData &elem) const
  {
    return elem.GetGeometryWidth() / elem.GetGeometryLength() * elems.size();
  }

  // Normalization of tangential electric field of port corresponding ∫|E|²ds = |Z₀| *
  // ∑(Wₑ/Lₑ). In this function we set the impedance magnitude|Z₀| = 1 in internal units (=
  // Z_freespace Ohm). The actual lumped impedance is frequency dependant for ports with L,C
  // so it is more convenient to add this factor later as needed.
  double GetExcitationFieldEtNormSqWithUnityZR() const
  {
    double norm_et = 0.0;
    for (const auto &el : elems)
    {
      norm_et += el->GetGeometryWidth() / el->GetGeometryLength();
    }
    return norm_et;
  }

  // Normalization of tangential electric field of port corresponding ∫|H|²ds = 1 / (|Z₀|
  // nₑₗₑₘₛ²) * ∑(Lₑ/Wₑ). Same details as in GetExcitationFieldEtNormSqWithUnityZR above.
  double GetExcitationFieldHtNormSqWithUnityZR() const
  {
    double norm_ht = 0.0;
    for (const auto &el : elems)
    {
      norm_ht += el->GetGeometryLength() / el->GetGeometryWidth();
    }
    norm_ht /= elems.size() * elems.size();
    return norm_ht;
  }

  constexpr bool HasExcitation() const { return excitation != 0; }

  // Real reference resistance used to normalize the incident-field amplitude of an excited
  // port. For a resistive port this is R, so the incident/reflected-wave normalization and
  // the port's own termination impedance coincide and behaviour is unchanged. For a purely
  // reactive excited port (R == 0) there is no real port resistance, so we fall back to the
  // unit reference impedance |Z_R| = 1 in internal units (= Z_freespace) purely to define a
  // finite drive amplitude; the reactance acts physically through the system-matrix
  // termination, and that port's own S column is referenced to this unit impedance.
  double GetExcitationRefResistance() const { return (std::abs(R) > 0.0) ? R : 1.0; }

  enum class Branch
  {
    TOTAL,
    R,
    L,
    C
  };
  std::complex<double> GetCharacteristicImpedance(double omega = 0.0,
                                                  Branch branch = Branch::TOTAL) const;

  double GetExcitationPower() const;
  double GetExcitationVoltage() const;

  std::complex<double> GetPower(GridFunction &E, GridFunction &B) const;
  std::complex<double> GetPowerLegacy(GridFunction &E, GridFunction &B) const;
  std::complex<double> GetSParameter(GridFunction &E) const;
  std::complex<double> GetVoltage(GridFunction &E) const;

  // Floquet-aware voltage at angular frequency omega (as GetVoltage(E) when there is no
  // Floquet wave vector or omega <= 0).
  bool UsesFloquetPhase(double omega) const;
  mfem::Vector GetFloquetWaveVector(double omega) const;
  std::complex<double> GetVoltage(GridFunction &E, double omega) const;
};

//
// A class handling lumped port boundaries and their postprocessing.
//
class LumpedPortOperator
{
private:
  // Mapping from port index to data structure containing port information and methods to
  // calculate circuit properties like voltage and current on lumped or multielement lumped
  // ports.
  std::map<int, LumpedPortData> ports;

  struct PortAttributeBins
  {
    mfem::Array<int> attr_to_port;
    std::vector<int> port_indices;
    bool unavailable = false;
  };

  // Batched libCEED surface functionals for lumped-port power and voltage. Individual
  // LumpedPortData evaluation remains available for port sets that cannot be batched.
  mutable std::unique_ptr<SurfaceFunctional> batched_power_func;
  mutable PortAttributeBins batched_power_bins;
  mutable std::unique_ptr<SurfaceFunctional> batched_voltage_func;
  mutable PortAttributeBins batched_voltage_bins;

  void SetUpBoundaryProperties(const std::map<int, config::LumpedPortData> &lumpedport,
                               const MaterialOperator &mat_op, const mfem::ParMesh &mesh);
  void PrintBoundaryInfo(const Units &units, const mfem::ParMesh &mesh);

public:
  LumpedPortOperator(const std::map<int, config::LumpedPortData> &lumpedport,
                     const Units &units, const MaterialOperator &mat_op,
                     const mfem::ParMesh &mesh);
  LumpedPortOperator(const IoData &iodata, const MaterialOperator &mat_op,
                     const mfem::ParMesh &mesh);

  // Access data structures for the lumped port with the given index.
  const LumpedPortData &GetPort(int idx) const;
  auto begin() const { return ports.begin(); }
  auto end() const { return ports.end(); }
  auto rbegin() const { return ports.rbegin(); }
  auto rend() const { return ports.rend(); }
  auto Size() const { return ports.size(); }

  // Compute port powers, batching disjoint libCEED surface-functional evaluations when
  // possible while preserving per-port scalar outputs.
  std::map<int, std::complex<double>> GetPowers(GridFunction &E, GridFunction &B) const;

  // Compute port voltages, batching disjoint libCEED mode-overlap evaluations when
  // possible while preserving per-port scalar outputs.
  std::map<int, std::complex<double>> GetVoltages(GridFunction &E) const;
  std::map<int, std::complex<double>> GetVoltages(GridFunction &E, double omega) const;

  // True when a Floquet wave vector is set: lumped-port excitations then carry the Floquet
  // phase and are assembled at each frequency (AddExcitationBdrCoefficientsFloquet).
  bool HasFloquetPhase() const;

  // True when lumped-port excitations go through the phased right-hand side: a Floquet
  // wave vector is set, or an excited port has an ExcitationWeight other than 1.
  bool UsesPhasedExcitation() const;

  // Returns array of lumped port attributes.
  mfem::Array<int> GetAttrList() const;
  mfem::Array<int> GetRsAttrList() const;
  mfem::Array<int> GetLsAttrList() const;
  mfem::Array<int> GetCsAttrList() const;

  // Add contributions to system matrices from lumped elements with nonzero inductance,
  // resistance, and/or capacitance.
  void AddStiffnessBdrCoefficients(double coeff, MaterialPropertyCoefficient &fb);
  void AddDampingBdrCoefficients(double coeff, MaterialPropertyCoefficient &fb);
  void AddMassBdrCoefficients(double coeff, MaterialPropertyCoefficient &fb);

  // Add contributions to the right-hand side source term vector for an incident field at
  // excited port boundaries, -U_inc/(iω) for the real version (versus the full -U_inc for
  // the complex one).
  void AddExcitationBdrCoefficients(int excitation_idx, SumVectorCoefficient &fb);

  // Same incident field times Re / Im of weight * exp(i k(omega).(x - x0)) (k = 0 without
  // a Floquet wave vector): the frequency domain source is i omega (fbc + i fbs).
  void AddExcitationBdrCoefficientsFloquet(int excitation_idx, double omega,
                                           SumVectorCoefficient &fbc,
                                           SumVectorCoefficient &fbs);
};

}  // namespace palace

#endif  // PALACE_MODELS_LUMPED_PORT_OPERATOR_HPP
