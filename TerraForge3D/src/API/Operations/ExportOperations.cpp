#include "API/Operations/ExportOperations.h"

#include "API/OperationHelpers.h"
#include "API/SchemaTemplate.h"
#include "Data/ApplicationState.h"
#include "Exporters/RawTextureExporter.h"
#include "Generators/GenerationManager.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>

namespace tf3d::api
{

    namespace
    {
        bool ReadRequiredString(const nlohmann::json &arguments, const char *field,
                                std::string &value, ApiResult &failure)
        {
            const auto it = arguments.find(field);
            if (it == arguments.end()) {
                failure = ApiResult::Failure(ApiErrorType::InvalidArguments,
                                             std::string("'") + field + "' is required.");
                return false;
            }
            if (!it->is_string()) {
                failure = ApiResult::Failure(ApiErrorType::InvalidArguments,
                                             std::string("'") + field + "' must be a string.");
                return false;
            }
            value = it->get<std::string>();
            return true;
        }

        bool ReadOptionalString(const nlohmann::json &arguments, const char *field,
                                std::string &value, ApiResult &failure)
        {
            const auto it = arguments.find(field);
            if (it == arguments.end()) {
                return true;
            }
            if (!it->is_string()) {
                failure = ApiResult::Failure(ApiErrorType::InvalidArguments,
                                             std::string("'") + field + "' must be a string.");
                return false;
            }
            value = it->get<std::string>();
            return true;
        }

        bool ReadOptionalNumber(const nlohmann::json &arguments, const char *field,
                                double &value, bool &present, ApiResult &failure)
        {
            present      = false;
            const auto it = arguments.find(field);
            if (it == arguments.end()) {
                return true;
            }
            if (!it->is_number()) {
                failure = ApiResult::Failure(ApiErrorType::InvalidArguments,
                                             std::string("'") + field + "' must be a number.");
                return false;
            }
            value   = it->get<double>();
            present = true;
            return true;
        }

        bool IsSafeStem(const std::string &name)
        {
            if (name.empty()) {
                return false;
            }
            for (const unsigned char ch : name) {
                if (!std::isalnum(ch) && ch != '_' && ch != '-') {
                    return false;
                }
            }
            return true;
        }

        bool IsPow2Plus1(int n)
        {
            return n > 2 && ((n - 1) & (n - 2)) == 0;
        }

        ApiResult ExportWasteborne(tf3d::data::ApplicationState *applicationState,
                                   const nlohmann::json &arguments)
        {
            std::string outputDir, name;
            ApiResult failure;
            if (!ReadRequiredString(arguments, "OutputDir", outputDir, failure) ||
                !ReadRequiredString(arguments, "Name", name, failure)) {
                return failure;
            }
            if (!IsSafeStem(name)) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments,
                                          "'Name' may only contain letters, digits, '_' and '-'.",
                                          {{"Name", name}});
            }
            std::string kind = "map";
            std::string biome;
            if (!ReadOptionalString(arguments, "Kind", kind, failure) ||
                !ReadOptionalString(arguments, "Biome", biome, failure)) {
                return failure;
            }
            if (kind != "map" && kind != "tile") {
                return ApiResult::Failure(ApiErrorType::InvalidArguments, "'Kind' must be 'map' or 'tile'.");
            }
            if (kind == "tile" && biome.empty()) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments, "'Biome' is required for Kind 'tile'.");
            }
            int variant = 0;
            if (const auto it = arguments.find("Variant"); it != arguments.end()) {
                if (!it->is_number_integer() || it->get<int>() < 0) {
                    return ApiResult::Failure(ApiErrorType::InvalidArguments, "'Variant' must be an integer >= 0.");
                }
                variant = it->get<int>();
            }
            double fieldMin = 0.0, fieldMax = 0.0, worldM = 0.0;
            bool haveFieldMin = false, haveFieldMax = false, haveWorldM = false;
            if (!ReadOptionalNumber(arguments, "FieldMin", fieldMin, haveFieldMin, failure) ||
                !ReadOptionalNumber(arguments, "FieldMax", fieldMax, haveFieldMax, failure) ||
                !ReadOptionalNumber(arguments, "WorldM", worldM, haveWorldM, failure)) {
                return failure;
            }

            if (applicationState == nullptr || applicationState->generationManager == nullptr ||
                applicationState->generationManager->GetHeightmapData() == nullptr) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments,
                                          "TerraForge3D has no generated heightfield to export yet.");
            }
            auto *generation = applicationState->generationManager;
            const int resolution = applicationState->mainMap.tileResolution;
            if (resolution < 2) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments, "The heightfield resolution is not ready.");
            }
            if (kind == "tile" && !IsPow2Plus1(resolution)) {
                return ApiResult::Failure(
                    ApiErrorType::InvalidArguments,
                    "Wasteborne tiles need a 2^n + 1 resolution (257 for 512 m tiles at 2 m); set the tile resolution first.",
                    {{"Resolution", resolution}});
            }
            const auto &stats = generation->GetFieldStatisticsResult();
            if (!haveFieldMin) {
                fieldMin = stats.valid ? stats.minimum : 0.0f;
            }
            if (!haveFieldMax) {
                fieldMax = stats.valid ? stats.maximum : 1.0f;
            }
            if (!(fieldMax > fieldMin)) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments, "'FieldMax' must be above 'FieldMin'.");
            }
            if (!haveWorldM) {
                worldM = kind == "tile" ? 512.0 : 8192.0;
            }

            std::unique_ptr<float[]> data(generation->GetHeightmapData()->GetCPUCopy());
            if (data == nullptr) {
                return ApiResult::Failure(ApiErrorType::TaskException, "Could not read the heightfield back from the GPU.");
            }
            const size_t count  = static_cast<size_t>(resolution) * static_cast<size_t>(resolution);
            const float range   = static_cast<float>(fieldMax - fieldMin);
            const float offset  = static_cast<float>(fieldMin);
            std::unique_ptr<float[]> normalized(new float[count]);
            for (size_t i = 0; i < count; ++i) {
                normalized[i] = (data[i] - offset) / range;
            }
            // Same vertical flip as the manual texture export, so both paths agree
            // about which way is north in the engine.
            for (int row = 0; row < resolution / 2; ++row) {
                auto *a = normalized.get() + static_cast<size_t>(row * resolution);
                auto *b = normalized.get() + static_cast<size_t>((resolution - row - 1) * resolution);
                std::swap_ranges(a, a + resolution, b);
            }

            std::error_code error;
            const std::filesystem::path dir(outputDir);
            std::filesystem::create_directories(dir, error);
            if (error) {
                return ApiResult::Failure(ApiErrorType::InvalidArguments,
                                          "Could not create the output directory.",
                                          {{"OutputDir", outputDir}});
            }
            const std::filesystem::path heightPath  = dir / (name + ".r16");
            const std::filesystem::path sidecarPath = dir / (name + ".terraforge.json");
            RawTextureExporter exporter;
            float progress = 0.0f;
            if (!exporter.ExportHeightmap(heightPath.string(), normalized.get(), 16, resolution, &progress)) {
                return ApiResult::Failure(ApiErrorType::TaskException,
                                          "Writing the RAW16 heightmap failed.",
                                          {{"HeightFile", heightPath.string()}});
            }

            const std::uint16_t one   = 1;
            const bool littleEndian   = *reinterpret_cast<const std::uint8_t *>(&one) == 1;
            nlohmann::json sidecar    = {
                {"format", 1},
                {"source", "TerraForge3D"},
                {"kind", kind},
                {"name", name},
                {"height_file", name + ".r16"},
                {"resolution", resolution},
                {"endian", littleEndian ? "little" : "big"},
                {"flipped", true},
                {"height_min_m", fieldMin},
                {"height_max_m", fieldMax},
                {"world_m", worldM},
                {"terrain_revision", generation->GetTerrainRevision()},
            };
            if (kind == "tile") {
                sidecar["biome"]   = biome;
                sidecar["variant"] = variant;
            }
            std::ofstream sidecarFile(sidecarPath, std::ios::out | std::ios::trunc);
            if (!sidecarFile.is_open()) {
                return ApiResult::Failure(ApiErrorType::TaskException,
                                          "Writing the sidecar failed.",
                                          {{"SidecarFile", sidecarPath.string()}});
            }
            sidecarFile << sidecar.dump(2) << '\n';
            sidecarFile.close();

            nlohmann::json result = sidecar;
            result["HeightFile"]  = heightPath.string();
            result["SidecarFile"] = sidecarPath.string();
            return ApiResult::Success(result);
        }
    } // namespace

    void RegisterExportOperations(OperationRegistry &operations, tf3d::data::ApplicationState *applicationState)
    {
        TF3D_API_REGISTER_OPERATION(
            operations,
            "Operations/Export/Definitions/ExportWasteborne.json",
            [applicationState](const nlohmann::json &arguments) {
                return ExportWasteborne(applicationState, arguments);
            });
    }

} // namespace tf3d::api
