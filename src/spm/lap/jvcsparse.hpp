//----------------------------------------------------------------------------------------------------------------------
///
/// \file       jvcsparse.hpp
/// \brief      Решение задачи о назначениях методом JVC для разреженных матриц
/// \addtogroup spm
/// \{
///

#pragma once

#include <vector>

#include <armadillo>

#include "spm/lap/assignmentresult.hpp"
#include "spm/lap/searchparam.hpp"
#include "spm/lap/sparse.hpp"

namespace SPM /// Специальная библиотека программных модулей (СБПМ)
{
namespace LAP /// Решение задачи о назначениях
{
///
/// \brief Метод Джонкера-Волгенанта-Кастаньона (Jonker-Volgenant-Castanon) решения задачи о назначениях для
/// разреженных матриц
/// \param[in] cc - вектор ненулевых элементов матрицы
/// \param[in] kk - вектор индексов колонок ненулевых элементов, размер равен количеству ненулевых элементов
/// \param[in] first - вектор начальных смещений в векторе сс; столбцы каждой строки уникальны
/// \param[in] sp - критерий поиска (минимум/максимум)
/// \param[in] infValue - положительный конечный параметр совместимости; не ограничивает стоимость
/// \param[in] resolution - точность для сравнения двух вещественных чисел
/// \param[out] rowsol - результат задачи о назначениях, размерность [dim] (индекс макс/мин элемента в i-ой строке)
/// "rowsol[i] = j" означает, что в i-ой строке выбран j-ый элемент
/// \param[out] lapcost - сумма назначенных элементов матрицы ценности assigncost
/// \param[in,out] u - необязательные потенциалы строк; пустой вектор заполняется при первом решении
/// \param[in,out] v - необязательные потенциалы столбцов; для тёплого старта передаются вместе с u
/// \param[in] rowsol_init - необязательное предыдущее назначение, которое решатель не изменяет
/// \details Потенциалы относятся к минимизации: для SP_Max используется отрицательная стоимость.
/// Предыдущее назначение сохраняется на существующих двойственно жёстких рёбрах. Неподходящие размеры
/// начальных потенциалов приводят к холодному старту. На отказе выходные параметры не изменяются.
/// \return SolutionFound - решение найдено; NoSolution - допустимого назначения нет
/// \throw std::invalid_argument, std::length_error при некорректных параметрах или формате CSR
///
TAssignmentResult JVCsparse( const std::vector<double> &cc, const std::vector<int> &kk, const std::vector<int> &first,
    TSearchParam sp, double infValue, double resolution, arma::ivec &rowsol, double &lapcost,
    arma::vec *u = nullptr, arma::vec *v = nullptr, const arma::ivec *rowsol_init = nullptr );

///
/// \brief Метод Джонкера-Волгенанта-Кастаньона (Jonker-Volgenant-Castanon) решения задачи о назначениях для
/// разреженных матриц
/// \param[in] csr - матрица в CSR формате (Compressed Sparse Row Yale format)
/// \param[in] sp - критерий поиска (минимум/максимум)
/// \param[in] infValue - положительный конечный параметр совместимости; не ограничивает стоимость
/// \param[in] resolution - точность для сравнения двух вещественных чисел
/// \param[out] rowsol - результат задачи о назначениях, размерность [dim] (индекс макс/мин элемента в i-ой строке)
/// "rowsol[i] = j" означает, что в i-ой строке выбран j-ый элемент
/// \param[out] lapcost - сумма назначенных элементов матрицы ценности assigncost
/// \param[in,out] u - необязательные потенциалы строк; пустой вектор заполняется при первом решении
/// \param[in,out] v - необязательные потенциалы столбцов; для тёплого старта передаются вместе с u
/// \param[in] rowsol_init - необязательное предыдущее назначение, которое решатель не изменяет
/// \details Потенциалы относятся к минимизации: для SP_Max используется отрицательная стоимость.
/// Предыдущее назначение сохраняется на существующих двойственно жёстких рёбрах. Неподходящие размеры
/// начальных потенциалов приводят к холодному старту. На отказе выходные параметры не изменяются.
/// \return SolutionFound - решение найдено; NoSolution - допустимого назначения нет
/// \throw std::invalid_argument, std::length_error при некорректных параметрах или формате CSR
///
TAssignmentResult JVCsparse( const Sparse::CMatrixCSR &csr, TSearchParam sp, double infValue, double resolution, arma::ivec &rowsol,
    double &lapcost, arma::vec *u = nullptr, arma::vec *v = nullptr,
    const arma::ivec *rowsol_init = nullptr );

} // namespace LAP
} // namespace SPM
/// \}
